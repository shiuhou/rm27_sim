"""Bounded asynchronous RGB requests to the existing native vision frontend."""
import hashlib
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import threading
import time

import numpy as np


class RGBObserver:
    """One in-flight request, one replaceable input and one replaceable result.

    submit() owns a synchronous RGB copy before returning. Only the worker
    touches the child's pipes; poll() never waits for inference. Host request
    times and the original simulation/source timestamps remain separate.
    """
    max_payload_bytes = 32 * 1024 * 1024
    max_header_bytes = 4096
    max_response_bytes = 256 * 1024
    max_context_bytes = 64 * 1024
    max_stderr_bytes = 64 * 1024

    def __init__(self, executable, config, output, timeout_s=.5, *, max_completed_records=4096,
                 record_results=True):
        self.executable, self.config = Path(executable).resolve(), Path(config).resolve()
        self.output = Path(output).resolve()
        if (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
                or not math.isfinite(timeout_s) or not 0 < timeout_s <= 60):
            raise ValueError('vision timeout_s must be finite and in (0, 60]')
        self.timeout_s = float(timeout_s)
        if type(max_completed_records) is not int or not 0 < max_completed_records <= 4096:
            raise ValueError('vision max_completed_records must be an integer in [1, 4096]')
        self.max_completed_records = max_completed_records
        if type(record_results) is not bool:
            raise ValueError('vision record_results must be boolean')
        self.record_results = record_results
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._process = self._thread = self._records = None
        self._pending = self._result = self._error = None
        self._last_identity = None
        self._stdout = bytearray()
        self._stderr = bytearray()
        self._stderr_open = True
        self._closed = False
        self._stats = dict(submitted=0, completed=0, replaced_frames=0,
                           replaced_results=0, max_pending_frames=0,
                           max_pending_results=0, requests_failed=0,
                           max_request_duration_ms=0., stderr_bytes=0,
                           stderr_truncated=False, completed_records=0,
                           max_completed_records=max_completed_records,
                           results_recording_enabled=record_results)

    @property
    def stats(self):
        with self._condition:
            result = dict(self._stats, pending_frames=int(self._pending is not None),
                          pending_results=int(self._result is not None),
                          child_pid=self._process.pid if self._process else None,
                          child_returncode=self._process.poll() if self._process else None,
                          worker_alive=bool(self._thread and self._thread.is_alive()),
                          results_closed=self._records is None or self._records.closed)
        return result

    def __enter__(self):
        if self._process is not None or self._closed:
            raise RuntimeError('vision observer cannot be entered twice')
        if not self.executable.is_file() or not os.access(self.executable, os.X_OK):
            raise ValueError('vision executable is missing or not executable')
        if not self.config.is_file():
            raise ValueError('vision configuration is missing')
        self.output.mkdir(parents=True, exist_ok=False)
        try:
            if self.record_results:self._records = (self.output/'results.jsonl').open('x')
            self._process = subprocess.Popen([str(self.executable), '--config', str(self.config)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                bufsize=0, start_new_session=True)
            for pipe in (self._process.stdin, self._process.stdout, self._process.stderr):
                os.set_blocking(pipe.fileno(), False)
            self._thread = threading.Thread(target=self._run, name='rgb-vision-observer')
            self._thread.start()
            return self
        except BaseException:
            self.close()
            raise

    def submit(self, rgb, metadata, telemetry):
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('vision input must be an H x W x 3 uint8 RGB array')
        height, width = rgb.shape[:2]
        if not width or not height or rgb.nbytes > self.max_payload_bytes:
            raise ValueError('vision RGB payload is empty or exceeds 32 MiB')
        context_bytes = json.dumps(dict(metadata=metadata, telemetry=telemetry),
                                   allow_nan=False, separators=(',', ':')).encode()
        if len(context_bytes) > self.max_context_bytes:
            raise ValueError('vision source metadata exceeds 64 KiB')
        context = json.loads(context_bytes)
        meta = context['metadata']
        if not isinstance(meta, dict) or not isinstance(context['telemetry'], dict):
            raise ValueError('vision metadata and telemetry must be objects')
        epoch = meta.get('stream_epoch', meta.get('stream_id', 0))
        sequence = meta.get('source_sequence')
        timestamp_ns = meta.get('timestamp_ns')
        for name, value, maximum in (('stream_epoch', epoch, 2**31-1),
                                     ('source_sequence', sequence, 2**53-1),
                                     ('timestamp_ns', timestamp_ns, (2**53-1)*1000)):
            if type(value) is not int or not 0 <= value <= maximum:
                raise ValueError(f'vision {name} is outside the protocol range')
        if meta.get('clock_domain') != 'mujoco_simulation' or meta.get('source_kind') != 'simulation':
            raise ValueError('vision input requires explicit simulation timestamp provenance')
        fmt = meta.get('format', {})
        if fmt and (fmt.get('fourcc') != 'RGB3' or fmt.get('width') != width
                    or fmt.get('height') != height or fmt.get('stride') != width*3):
            raise ValueError('vision RGB dimensions/format differ from capture metadata')
        header = dict(protocol='rm27-rgb-v1', stream_epoch=epoch, source_sequence=sequence,
                      simulation_timestamp_us=timestamp_ns//1000, width=width, height=height,
                      stride=width*3)
        encoded = json.dumps(header, separators=(',', ':')).encode()+b'\n'
        if len(encoded) > self.max_header_bytes:
            raise ValueError('vision header exceeds protocol limit')
        with self._condition:
            self._raise_error()
            if self._process is None or self._closed:
                raise RuntimeError('vision observer is not running')
            identity = (epoch, sequence, timestamp_ns//1000)
            if self._last_identity is not None:
                old_epoch, old_sequence, old_stamp = self._last_identity
                if epoch < old_epoch or (epoch == old_epoch and
                        (sequence <= old_sequence or identity[2] <= old_stamp)):
                    raise ValueError('vision source identity must advance within its stream epoch')
            request = (encoded, rgb.tobytes(order='C'), header, context)
            if self._pending is not None:
                self._stats['replaced_frames'] += 1
            self._pending = request
            self._last_identity = identity
            self._stats['submitted'] += 1
            self._stats['max_pending_frames'] = 1
            self._condition.notify()

    def _raise_error(self):
        if self._error is not None:
            raise RuntimeError(f'vision observer failed: {self._error}') from self._error

    def poll(self):
        with self._condition:
            self._raise_error()
            result, self._result = self._result, None
            return result

    def _read_stderr(self):
        try:
            chunk = os.read(self._process.stderr.fileno(), 65536)
        except BlockingIOError:
            return
        if chunk:
            self._stderr.extend(chunk)
            with self._condition:
                self._stats['stderr_bytes'] += len(chunk)
                if len(self._stderr) > self.max_stderr_bytes:
                    del self._stderr[:-self.max_stderr_bytes]
                    self._stats['stderr_truncated'] = True
        else:self._stderr_open = False

    def _exchange(self, header, payload, deadline):
        outgoing = (memoryview(header), memoryview(payload))
        part = offset = 0
        while True:
            if self._stop.is_set():
                raise InterruptedError('vision observer closing')
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError('vision RGB request exceeded host deadline')
            if b'\n' in self._stdout:
                line, _, remainder = self._stdout.partition(b'\n')
                self._stdout = bytearray(remainder)
                if part < len(outgoing):
                    raise ValueError('vision child replied before receiving the complete RGB payload')
                if remainder:
                    raise ValueError('vision child returned extra output records')
                return line
            read = [self._process.stdout]
            if self._stderr_open:read.append(self._process.stderr)
            write = [self._process.stdin] if part < len(outgoing) else []
            ready, writable, _ = select.select(read, write, [], min(.05, remaining))
            if self._process.stderr in ready:
                self._read_stderr()
            if self._process.stdout in ready:
                chunk = os.read(self._process.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError(f'vision child closed stdout (exit={self._process.poll()})')
                self._stdout.extend(chunk)
                if len(self._stdout) > self.max_response_bytes:
                    raise ValueError('vision child response exceeds 256 KiB')
            if writable:
                try:
                    count = os.write(self._process.stdin.fileno(), outgoing[part][offset:offset+65536])
                except BlockingIOError:
                    continue
                offset += count
                if offset == len(outgoing[part]):
                    part += 1; offset = 0

    def _run(self):
        try:
            while not self._stop.is_set():
                with self._condition:
                    while self._pending is None and not self._stop.is_set():
                        self._condition.wait(.05)
                        if self._stderr_open:self._read_stderr()
                        if self._stop.is_set():break
                        if self._process.poll() is not None:
                            raise RuntimeError(f'vision child exited while idle (exit={self._process.returncode})')
                        if select.select([self._process.stdout], [], [], 0)[0]:
                            raise ValueError('vision child returned unsolicited output records')
                    if self._stop.is_set():break
                    encoded, payload, header, context = self._pending
                    self._pending = None
                    if self._stats['completed'] >= self.max_completed_records:
                        raise RuntimeError('vision completed-record limit reached')
                started = time.monotonic_ns()
                line = self._exchange(encoded, payload, time.monotonic()+self.timeout_s)
                estimate = json.loads(line)
                if not isinstance(estimate, dict) or not isinstance(estimate.get('pixel_measurement'), dict):
                    raise ValueError('vision child response lacks a pixel_measurement object')
                echo = estimate.get('rgb_stream')
                if not isinstance(echo, dict) or any(echo.get(key) != value for key, value in header.items()):
                    raise ValueError('vision child response source identity does not match its request')
                ended = time.monotonic_ns()
                result = dict(context, estimate=estimate,
                              host_processing_started_monotonic_ns=started,
                              host_processing_completed_monotonic_ns=ended)
                if self._records is not None:
                    # Preserve the owned attitude used by the pixel consumer,
                    # without duplicating the full navigation telemetry log.
                    telemetry = context['telemetry']
                    attitude = {}
                    if 'quaternion' in telemetry:
                        attitude['quaternion_wxyz_frd_to_ned'] = telemetry['quaternion']
                    if 'attitude_time' in telemetry:
                        attitude['receipt_simulation_s'] = telemetry['attitude_time']
                    timings = telemetry.get('source_timing')
                    timing = timings.get('ATTITUDE_QUATERNION') if isinstance(timings, dict) else None
                    if isinstance(timing, dict):
                        attitude['source_timing'] = {key: timing[key] for key in (
                            'timestamp_field', 'timestamp_unit', 'clock_domain', 'source_epoch',
                            'last_accepted_source_timestamp', 'last_accepted_receipt_sim_time',
                            'valid') if key in timing}
                    record = dict(stream_epoch=header['stream_epoch'], source_sequence=header['source_sequence'],
                                  simulation_timestamp_us=header['simulation_timestamp_us'],
                                  rgb_sha256=hashlib.sha256(payload).hexdigest(), metadata=context['metadata'],
                                  estimate=estimate, capture_attitude=attitude,
                                  host_processing_started_monotonic_ns=started,
                                  host_processing_completed_monotonic_ns=ended)
                    line = json.dumps(record, allow_nan=False, ensure_ascii=False, separators=(',', ':'))+'\n'
                    if len(line.encode()) > self.max_context_bytes+self.max_response_bytes+4096:
                        raise ValueError('vision completed record exceeds its bounded size')
                    self._records.write(line)
                    self._records.flush()
                with self._condition:
                    if self._result is not None:self._stats['replaced_results'] += 1
                    self._result = result
                    self._stats['completed'] += 1
                    self._stats['completed_records'] += int(self._records is not None)
                    self._stats['max_pending_results'] = 1
                    self._stats['max_request_duration_ms'] = max(self._stats['max_request_duration_ms'],
                                                                (ended-started)/1e6)
        except BaseException as exc:
            if not self._stop.is_set():
                with self._condition:
                    self._error = exc
                    self._stats['requests_failed'] += 1
        finally:
            self._terminate()

    def _terminate(self):
        process = self._process
        if process is not None and process.poll() is None:
            try:os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:pass
            try:process.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                try:os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:pass
                process.wait(timeout=1.)

    def close(self):
        if self._closed:return
        self._closed = True
        self._stop.set()
        with self._condition:
            self._pending = None
            self._condition.notify()
        self._terminate()
        if self._thread is not None:
            self._thread.join(timeout=2.)
            if self._thread.is_alive():
                raise RuntimeError('vision observer worker did not stop')
        if self._process is not None:
            self._read_stderr()
            for pipe in (self._process.stdin, self._process.stdout, self._process.stderr):pipe.close()
        if self._records is not None:self._records.close()
        if self._stderr:
            (self.output/'stderr.log').write_bytes(self._stderr)

    def __exit__(self, kind, error, traceback):
        try:self.close()
        except Exception as close_error:
            if error is None:raise
            error.add_note(f'Vision observer cleanup also failed: {close_error}')
        if error is None:self._raise_error()
