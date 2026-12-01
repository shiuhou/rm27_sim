"""Bounded simulated RGB-to-bearing adapter for a separate local mission process."""
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import socket
import time
import xml.etree.ElementTree as ET

from rm27_sim.replay.onboard_camera import CameraConfig, OnboardRecording
from rm27_sim.replay.vision_observer import RGBObserver
from .visual_heading import admit_measurement, pixel_heading


CAMERA = CameraConfig(max_frames=1600)
MARKER = 'first_flight_visual_marker'


def compose_scene(root, body, *, landmark=None):
    """Add a declared camera and green fixture, preserving aircraft physics."""
    material = MARKER + '_material'
    if any(item.get('name') in (CAMERA.name, MARKER, material) for item in root.iter()):
        raise ValueError('Visual camera or marker already exists')
    attributes = CAMERA.xml_attributes(body.get('name'))
    attributes.pop('body')
    ET.SubElement(body, 'camera', **attributes)
    if landmark is not None:
        return dict(camera=asdict(CAMERA), landmark=landmark)
    assets = root.find('asset')
    if assets is None:
        assets = ET.SubElement(root, 'asset')
    ET.SubElement(assets, 'material', name=material, rgba='0 1 0 1',
                  emission='1', specular='0', shininess='0')
    ET.SubElement(root.find('worldbody'), 'geom', name=MARKER, type='sphere',
                  pos='3 0 1', size='.07', material=material, contype='0', conaffinity='0', group='0')
    return dict(camera=asdict(CAMERA), landmark=dict(name=MARKER, position_nwu_m=[3., 0., 1.],
                front_normal_nwu=[-1., 0., 0.], radius_m=.07, collision=False,
                provenance='declared simulation fixture; not a surveyed physical marker'))


def _endpoint(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 2 or value[0] != '127.0.0.1'
            or type(value[1]) is not int or not 1 <= value[1] <= 65535):
        raise ValueError('Visual observations require explicit 127.0.0.1 UDP endpoints')
    return tuple(value)


def _attitude_reason(telemetry, captured_simulation_s):
    """Admit received PX4 attitude; receipt age is not source/exposure latency."""
    try:
        timing = telemetry['source_timing']['ATTITUDE_QUATERNION']
        if (timing.get('valid') is not True or timing.get('clock_domain') != 'px4_boot'
                or timing.get('timestamp_field') != 'time_boot_ms' or timing.get('timestamp_unit') != 'ms'
                or type(timing.get('last_accepted_source_timestamp')) is not int):
            return 'invalid_capture_attitude_source'
        receipt = telemetry['attitude_time']
        age_ns = round(captured_simulation_s * 1e9) - round(receipt * 1e9)
        if not 0 <= age_ns <= 100_000_000:
            return 'stale_capture_attitude'
        quaternion = telemetry['quaternion']
        if (len(quaternion) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in quaternion)
                or abs(math.sqrt(sum(v*v for v in quaternion))-1) > .02):
            return 'invalid_capture_quaternion'
    except (KeyError, TypeError, ValueError, OverflowError):
        return 'missing_capture_attitude'
    return None


class VisualSensor:
    """Render at 10 Hz; inference and datagram delivery never wait for a result.

    Only the latest accepted PX4 estimated attitude at capture forms a bearing.
    Original simulator and PX4 boot timestamps remain in detector evidence;
    the local mission receives the actual host render-start monotonic time.
    """
    def __init__(self, plant, output, detector, detector_config, *, bind, peer, source_id, clock_epoch,
                 marker_light=None):
        self.plant, self.output = plant, Path(output).resolve()
        self.detector, self.detector_config = Path(detector).resolve(), Path(detector_config).resolve()
        self.bind, self.peer = _endpoint(bind), _endpoint(peer)
        for value in (source_id, clock_epoch):
            if not isinstance(value, str) or not value or len(value) > 128:
                raise ValueError('Visual source and host boot ID must be nonempty bounded strings')
        self.source_id, self.clock_epoch = source_id, clock_epoch
        self.marker_light = marker_light
        self.resources = ExitStack()
        self.camera = self.observer = self.socket = self.log = None
        self.entered = False
        self.digest = hashlib.sha256()
        self.summary = dict(passed=False, scope='simulated RGB bearing transport; no flight qualification',
            source_id=source_id, clock_epoch=clock_epoch, bind=self.bind, peer=self.peer,
            sent=0, accepted=0, rejected=0, send_drops=0, rejection_reasons={},
            raw_images_recorded=False, truth_attitude_used=False,
            attitude_pairing='latest accepted PX4 estimate at capture; receipt age <=0.1 simulation seconds; source latency unmeasured')

    def __enter__(self):
        if self.entered:
            raise RuntimeError('Visual sensor cannot be entered twice')
        self.entered = True
        self.output.mkdir(parents=True, exist_ok=False)
        try:
            self.summary['inputs_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                             for p in (self.detector, self.detector_config)}
            from rm27_sim.replay import onboard_camera, vision_observer
            from . import visual_heading
            sources = (Path(__file__), Path(onboard_camera.__file__),
                       Path(vision_observer.__file__), Path(visual_heading.__file__))
            self.summary['source_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
            self.socket = self.resources.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            self.socket.bind(self.bind)
            self.socket.setblocking(False)
            self.log = self.resources.enter_context((self.output/'observations.jsonl').open('x'))
            self.camera = self.resources.enter_context(OnboardRecording(self.plant, self.output/'camera',
                asdict(CAMERA), dict(source_id=self.source_id, inputs_sha256=self.summary['inputs_sha256']),
                record_raw=False, marker_light=self.marker_light))
            self.observer = self.resources.enter_context(RGBObserver(self.detector, self.detector_config,
                self.output/'detector', timeout_s=.5, max_completed_records=CAMERA.max_frames))
            self.started_simulation_s = float(self.plant.data.time)
            return self
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise

    def _emit(self, result):
        metadata = result['metadata']
        measurement, reason = admit_measurement(result, float(self.plant.data.time), .3, CAMERA)
        reason = metadata.get('attitude_rejection') or reason
        captured_ns = metadata['host_render_started_monotonic_ns']
        if not 0 <= time.monotonic_ns() - captured_ns <= 300_000_000:
            reason = 'stale_host_observation'
        bearing = None
        if reason is None:
            reason = _attitude_reason(result['telemetry'], metadata['timestamp_ns']/1e9)
            if reason is None:
                try:
                    bearing = pixel_heading(measurement.pixel, CAMERA, result['telemetry']['quaternion'])
                except (TypeError, ValueError):
                    reason = 'invalid_capture_bearing'
        message = dict(schema_version=1, source_id=self.source_id, epoch=0,
            sequence=metadata['source_sequence'], captured_monotonic_s=captured_ns/1e9,
            bearing_rad=bearing, clock_domain='linux_monotonic', clock_epoch=self.clock_epoch)
        encoded = json.dumps(message, allow_nan=False, separators=(',', ':')).encode()
        try:
            self.socket.sendto(encoded, self.peer)
            self.summary['sent'] += 1
            self.digest.update(encoded)
            delivered = True
        except BlockingIOError:
            self.summary['send_drops'] += 1
            delivered = False
        self.summary['accepted' if reason is None else 'rejected'] += 1
        if reason:
            counts = self.summary['rejection_reasons']
            counts[reason] = counts.get(reason, 0) + 1
        self.log.write(json.dumps(dict(message=message, delivered=delivered, rejection=reason,
            simulation_timestamp_ns=metadata['timestamp_ns']), allow_nan=False) + '\n')
        self.log.flush()

    def step(self, runtime):
        if self.observer is None:
            raise RuntimeError('Visual sensor is not open')
        if float(self.plant.data.time) - self.started_simulation_s > 160.:
            raise RuntimeError('Visual sensor reached its 160 second capture bound')
        result = self.observer.poll()
        if result is not None:
            self._emit(result)
        if self.camera.capture('VISUAL'):
            metadata = dict(self.camera.last_metadata)
            reason = _attitude_reason(runtime.telemetry, metadata['timestamp_ns']/1e9)
            metadata['attitude_rejection'] = reason
            # RGBObserver synchronously owns a deep copy before the next PX4 receive.
            telemetry = ({key: runtime.telemetry[key] for key in ('quaternion', 'attitude_time', 'source_timing')}
                         if reason is None else {})
            self.observer.submit(self.camera.rgb, metadata, telemetry)

    def __exit__(self, kind, error, traceback):
        failure = error
        try:
            if self.camera is not None and not self.camera.finished:
                self.camera.finish(kind is None, 'sensor_context_complete' if kind is None else f'{kind.__name__}: {error}')
        except BaseException as closing_error:
            failure = failure or closing_error
        finally:
            try:
                self.resources.__exit__(kind, error, traceback)
            except BaseException as closing_error:
                failure = failure or closing_error
            if self.camera is not None:
                self.summary['camera'] = self.camera.summary
            if self.observer is not None:
                self.summary['observer'] = self.observer.stats
            try:
                self.summary['sources_unchanged'] = all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest
                    for key in ('source_sha256', 'inputs_sha256') for p, digest in self.summary.get(key, {}).items())
            except OSError as source_error:
                self.summary['sources_unchanged'] = False
                failure = failure or source_error
            self.summary['passed'] = bool(failure is None and self.summary['sent'] and not self.summary['send_drops']
                and self.camera is not None and self.camera.summary['passed'] and self.observer is not None
                and self.observer.stats['completed'] and not self.observer.stats['requests_failed']
                and self.summary['sources_unchanged'])
            self.summary['datagrams_sha256'] = self.digest.hexdigest()
            if failure is not None:
                self.summary['failure'] = f'{type(failure).__name__}: {failure}'
            (self.output/'summary.json').write_text(json.dumps(self.summary, indent=2, allow_nan=False) + '\n')
        if error is None and failure is not None:
            raise failure
