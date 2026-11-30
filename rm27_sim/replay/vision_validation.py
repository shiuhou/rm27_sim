"""Replay exact recorded RGB through the existing detector and compare outputs."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np

from .vision_observer import RGBObserver


MAX_RESULT_LINE_BYTES = 1024 * 1024
HOST_ESTIMATE_TIMINGS = {'classical_detection_ms', 'model_inference_ms'}
HOST_STREAM_TIMINGS = {'host_header_received_us', 'host_payload_received_us',
                       'host_processing_start_us', 'host_processing_end_us', 'processing_ms'}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _nonfinite(value):
    raise ValueError(f'Nonfinite detector result JSON: {value}')


def _read_result(stream):
    line = stream.readline(MAX_RESULT_LINE_BYTES + 1)
    if not line:
        return None
    if len(line) > MAX_RESULT_LINE_BYTES or not line.endswith(b'\n'):
        raise ValueError('Detector result JSONL line exceeds bound or is truncated')
    row = json.loads(line, parse_constant=_nonfinite)
    if not isinstance(row, dict) or not isinstance(row.get('metadata'), dict) or not isinstance(row.get('estimate'), dict):
        raise ValueError('Detector result requires metadata and estimate objects')
    metadata = row['metadata']
    epoch = metadata.get('stream_epoch', metadata.get('stream_id', 0))
    sequence, timestamp_ns = metadata.get('source_sequence'), metadata.get('timestamp_ns')
    if any(type(value) is not int or value < 0 for value in (epoch, sequence, timestamp_ns)):
        raise ValueError('Invalid detector result source identity')
    expected = dict(stream_epoch=epoch, source_sequence=sequence,
                    simulation_timestamp_us=timestamp_ns // 1000)
    if any(type(row.get(key)) is not int or row[key] != value for key, value in expected.items()):
        raise ValueError('Detector result identity disagrees with its capture metadata')
    if (not isinstance(row.get('rgb_sha256'), str) or len(row['rgb_sha256']) != 64 or
            any(character not in '0123456789abcdef' for character in row['rgb_sha256'])):
        raise ValueError('Detector result lacks an exact RGB SHA-256')
    return row


def _identity(metadata):
    return metadata.get('stream_epoch', metadata.get('stream_id', 0)), metadata['source_sequence']


def _deterministic(estimate):
    """Retain every source/state/pixel field; omit measured host execution time."""
    result = {key: value for key, value in estimate.items() if key not in HOST_ESTIMATE_TIMINGS}
    if not isinstance(result.get('rgb_stream'), dict):
        raise ValueError('Detector estimate lacks its RGB source echo')
    result['rgb_stream'] = {key: value for key, value in result['rgb_stream'].items()
                            if key not in HOST_STREAM_TIMINGS}
    return result


def _encoded(estimate):
    return json.dumps(estimate, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'


def verify(recording_manifest, expected_results_jsonl, detector, detector_config, output):
    """Verify completed requests, including warmup, in constant frame memory.

    Expected JSONL comes from RGBObserver's worker, including results replaced
    before a flight consumer polls them. Only those recorded source identities
    are submitted, one at a time; gaps retain the original detector chronology.
    An error writes a FAIL summary and raises. An existing output is untouched.
    """
    from rm27_tracking.recording import RecordingSource

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    paths = {'recording_manifest': Path(recording_manifest).resolve(),
             'expected_results_jsonl': Path(expected_results_jsonl).resolve(),
             'detector': Path(detector).resolve(), 'detector_config': Path(detector_config).resolve()}
    if paths['recording_manifest'].is_dir():
        paths['recording_manifest'] /= 'manifest.json'
    summary = dict(passed=False, status='RUNNING', reason='validation_in_progress',
        scope='Exact raw RGB and deterministic original detector replay, including pre-vision warmup; no flight or hardware qualification',
        input_paths={key: str(value) for key, value in paths.items()},
        recording_frames=0, compared_requests=0, skipped_recorded_frames=0, confirmed_measurements=0,
        excluded_host_timing_fields=sorted(HOST_ESTIMATE_TIMINGS) +
            ['rgb_stream.' + key for key in sorted(HOST_STREAM_TIMINGS)],
        rm27_tracking_version=importlib.metadata.version('rm27-tracking'))
    source = observer = None
    started = time.monotonic()
    try:
        summary['input_sha256'] = {key: _sha256(path) for key, path in paths.items()}
        source = RecordingSource(paths['recording_manifest'], max_frame_bytes=RGBObserver.max_payload_bytes)
        frame_limit = source.manifest['frame_count']
        if frame_limit == 0:
            raise ValueError('Detector replay requires a nonempty complete recording')
        expected_digest, replay_digest, rgb_digest = (hashlib.sha256() for _ in range(3))
        previous_expected = None
        with paths['expected_results_jsonl'].open('rb') as expected_stream:
            expected = _read_result(expected_stream)
            if expected is None:
                raise ValueError('Detector results are empty; warmup and completed requests are required')
            with RGBObserver(paths['detector'], paths['detector_config'], output/'observer',
                             timeout_s=5., max_completed_records=frame_limit, record_results=False) as observer:
                for frame in source:
                    summary['recording_frames'] += 1
                    metadata = frame.acquisition_metadata
                    if expected is None:
                        summary['skipped_recorded_frames'] += 1
                        continue
                    source_identity, expected_identity = _identity(metadata), _identity(expected['metadata'])
                    if previous_expected is not None and expected_identity <= previous_expected:
                        raise ValueError('Duplicate or reversed expected detector source identity')
                    if expected_identity < source_identity:
                        raise ValueError(f'Expected detector source {expected_identity} is absent from recording')
                    if expected_identity != source_identity:
                        summary['skipped_recorded_frames'] += 1
                        continue
                    original_metadata = expected['metadata']
                    if any(key not in metadata or metadata[key] != value for key, value in original_metadata.items()):
                        raise ValueError(f'Detector capture metadata differs from recording at {source_identity}')
                    fmt = metadata['format']
                    if fmt['fourcc'] != 'RGB3' or fmt['stride'] != fmt['width'] * 3:
                        raise ValueError('Exact detector replay requires the original contiguous RGB3 recording')
                    rgb = np.ascontiguousarray(frame.image[:, :, ::-1])
                    digest = hashlib.sha256(memoryview(rgb)).hexdigest()
                    if digest != metadata['sha256'] or digest != expected['rgb_sha256']:
                        raise ValueError(f'Original detector RGB hash differs from recording at {source_identity}')
                    observer.submit(rgb, metadata, {})
                    deadline = time.monotonic() + observer.timeout_s + 1
                    result = None
                    while result is None and time.monotonic() < deadline:
                        result = observer.poll()
                        if result is None:
                            time.sleep(.002)
                    if result is None:
                        raise TimeoutError('Detector replay did not complete within its host deadline')
                    original, replay = _deterministic(expected['estimate']), _deterministic(result['estimate'])
                    original_encoded, replay_encoded = _encoded(original), _encoded(replay)
                    if original_encoded != replay_encoded:
                        changed = sorted(key for key in original.keys() | replay.keys()
                                         if _encoded(original.get(key)) != _encoded(replay.get(key)))
                        raise ValueError(f'Deterministic detector estimate mismatch at {source_identity}: {changed[:8]}')
                    expected_digest.update(original_encoded)
                    replay_digest.update(replay_encoded)
                    rgb_digest.update(memoryview(rgb))
                    summary['compared_requests'] += 1
                    summary['confirmed_measurements'] += int(replay['pixel_measurement']['valid'])
                    if summary['compared_requests'] > frame_limit:
                        raise ValueError('Detector results exceed the recording frame count')
                    previous_expected = expected_identity
                    expected = _read_result(expected_stream)
                if expected is not None:
                    raise ValueError('Detector results contain sources beyond the complete recording')
                stats = observer.stats
                if (stats['completed'] != summary['compared_requests'] or stats['replaced_frames'] or
                        stats['replaced_results'] or stats['requests_failed']):
                    raise ValueError('One-at-a-time detector replay counters are inconsistent')
        if summary['compared_requests'] == 0:
            raise ValueError('No original detector request was reproduced')
        if any(_sha256(path) != summary['input_sha256'][key] for key, path in paths.items()):
            raise ValueError('Detector replay inputs changed during validation')
        summary.update(passed=True, status='PASS', reason='completed',
                       expected_estimates_sha256=expected_digest.hexdigest(),
                       replay_estimates_sha256=replay_digest.hexdigest(),
                       compared_raw_rgb_sha256=rgb_digest.hexdigest(),
                       original_inputs_unchanged=True)
    except BaseException as error:
        summary.update(passed=False, status='FAIL', reason=f'{type(error).__name__}: {error}'[:1024])
        raise
    finally:
        if source is not None:
            source.close()
            summary['recording'] = source.stats
        if observer is not None:
            summary['observer'] = observer.stats
        summary['elapsed_wall_s'] = time.monotonic() - started
        (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary
