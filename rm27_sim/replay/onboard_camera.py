"""Passive body-mounted RGB acquisition during a simulation, with bounded storage."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import monotonic_ns

import mujoco
import numpy as np


@dataclass(frozen=True)
class CameraConfig:
    width: int = 640
    height: int = 480
    fps: float = 10.0
    max_frames: int = 450
    max_payload_bytes: int = 512 * 1024 * 1024
    name: str = 'sitl_camera'
    position_body_m: tuple = (.06, 0., .008)
    xyaxes: tuple = (0., -1., 0., 0., 0., 1.)
    vertical_fov_degrees: float = 70.

    def __post_init__(self):
        for key in ('width', 'height', 'max_frames', 'max_payload_bytes'):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f'camera {key} must be a positive integer')
        if self.width > 65535 or self.height > 65535:
            raise ValueError('camera dimensions exceed the recording schema')
        if self.max_frames > 2**32:
            raise ValueError('camera max_frames exceeds the source-sequence range')
        if (isinstance(self.fps, bool) or not isinstance(self.fps, (int, float)) or
                not np.isfinite(self.fps) or not 0 < self.fps <= 250):
            raise ValueError('camera fps must be finite and in (0, 250]')
        if (isinstance(self.vertical_fov_degrees, bool) or
                not isinstance(self.vertical_fov_degrees, (int, float)) or
                not np.isfinite(self.vertical_fov_degrees) or not 1 < self.vertical_fov_degrees < 179):
            raise ValueError('camera FOV must be finite and in (1, 179) degrees')
        position, axes = np.asarray(self.position_body_m, float), np.asarray(self.xyaxes, float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError('camera position must be a finite three-vector')
        if (axes.shape != (6,) or not np.isfinite(axes).all() or
                not np.isclose(np.linalg.norm(axes[:3]), 1) or
                not np.isclose(np.linalg.norm(axes[3:]), 1) or
                not np.isclose(np.dot(axes[:3], axes[3:]), 0, atol=1e-6)):
            raise ValueError('camera xyaxes must be orthogonal unit vectors')
        if not isinstance(self.name, str) or not self.name or any(c.isspace() for c in self.name):
            raise ValueError('camera name must be a nonempty identifier')
        if self.width * self.height * 3 > 128 * 1024 * 1024:
            raise ValueError('camera frame exceeds the shared replay memory limit')

    def xml_attributes(self, body):
        return {'body': body, 'name': self.name, 'mode': 'fixed',
                'pos': ' '.join(map(str, self.position_body_m)),
                'xyaxes': ' '.join(map(str, self.xyaxes)),
                'fovy': str(self.vertical_fov_degrees), 'ipd': '0'}


def apply_marker_light(model, scene, marker_light=None):
    """Apply an explicit light state after update_scene, without changing the model.

    A caller selects an already registered geometry by exact name. None preserves
    the original appearance. Emission is a synthetic rendering coefficient, not
    measured radiometry or a change to source assets, geometry or collision.
    """
    if marker_light is None:
        return None
    if not isinstance(marker_light, dict) or set(marker_light) != {'geom_name', 'emission'}:
        raise ValueError('marker_light requires only geom_name and emission')
    name, emission = marker_light['geom_name'], marker_light['emission']
    if not isinstance(name, str) or not name:
        raise ValueError('marker_light geom_name must be a nonempty exact geometry name')
    if (isinstance(emission, bool) or not isinstance(emission, (int, float)) or
            not np.isfinite(emission) or not 0 <= emission <= 1):
        raise ValueError('marker_light emission must be finite and in [0, 1]')
    identifier = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if identifier < 0:
        raise ValueError(f'marker_light geometry is absent from model: {name}')
    matches = [geom for geom in scene.geoms[:scene.ngeom]
               if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid == identifier]
    if len(matches) != 1:
        raise ValueError(f'marker_light requires one rendered geometry: {name}')
    geom = matches[0]
    before = float(geom.emission)
    geom.emission = emission
    return {'geom_name': name, 'geom_id': identifier,
            'model_material_id': int(model.geom_matid[identifier]),
            'render_material_id': int(geom.matid), 'render_data_id': int(geom.dataid),
            'original_emission': before, 'emission': float(geom.emission),
            'provenance': 'renderer-only synthetic lamp state; not calibrated physical illumination'}


class OnboardRecording:
    """One render buffer, synchronous raw writer, no image-to-control connection.

    capture() observes the actual current simulation state after a HIL step.
    Scheduled slots missed by a caller are counted, never fabricated as images.
    Completion must be explicitly declared by the simulation owner.
    """
    def __init__(self, plant, output, camera_config, source_metadata, *, frame_effect=None,
                 record_raw=True, marker_light=None):
        from rm27_tracking.recording import RecordingWriter
        from rm27_tracking.runtime import Latencies
        self.plant, self.output = plant, Path(output).resolve()
        self.config = CameraConfig(**camera_config)
        self.source_metadata = dict(source_metadata)
        if type(record_raw) is not bool:
            raise TypeError('camera record_raw must be boolean')
        self.record_raw = record_raw
        if frame_effect is not None and not callable(frame_effect):
            raise TypeError('camera frame_effect must be callable')
        self.frame_effect = frame_effect
        self.marker_light = dict(marker_light) if marker_light is not None else None
        self._writer_class = RecordingWriter
        self.writer = self.renderer = None
        self.latency = Latencies()
        self.digest = hashlib.sha256()
        self.next_slot = self.count = self.skipped_slots = 0
        self.first_stamp = self.last_stamp = None
        self.last_observed_time = None
        # Valid until the next capture; asynchronous consumers must own copies.
        self.last_metadata = None
        self.finished = False
        self.summary = {'passed': False, 'complete': False, 'reason': 'not_started',
                        'scope': 'passive simulated body-mounted camera; no control consumer',
                        'config': asdict(self.config), 'source_version': self.source_metadata,
                        'recorded_frames': 0, 'captured_frames': 0, 'record_raw': record_raw,
                        'recording': 'recording/manifest.json' if record_raw else None,
                        'clock_domain': 'mujoco_simulation', 'timestamp_semantic': 'simulation_state',
                        'mount_provenance': 'software test configuration, not a physical camera calibration',
                        'previews': {}}

    def _publish(self):
        temporary = self.output / '.summary.tmp'
        temporary.write_text(json.dumps(self.summary, indent=2, allow_nan=False) + '\n')
        temporary.replace(self.output / 'summary.json')

    def __enter__(self):
        self.output.mkdir(parents=True, exist_ok=False)
        self.summary['reason'] = 'recording_in_progress'
        self._publish()
        try:
            model = self.plant.model
            self.camera_id = model.camera(self.config.name).id
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.config.width)
            model.vis.global_.offheight = max(model.vis.global_.offheight, self.config.height)
            if self.record_raw:
                self.writer = self._writer_class(self.output / 'recording', self.config.max_payload_bytes)
            self.renderer = mujoco.Renderer(model, height=self.config.height, width=self.config.width,
                                           max_geom=max(10000, model.ngeom + model.nsite + model.nbody + 1000))
            self.scene_option = mujoco.MjvOption()
            # Aircraft use group 5 for the range sensor's self-intersection mask.
            # They remain visible to this passive camera; collision masks do not change.
            self.scene_option.geomgroup[5] = 1
            self.rgb = np.empty((self.config.height, self.config.width, 3), np.uint8)
            from OpenGL import GL
            self.summary['render_environment'] = {
                'backend': mujoco.GLContext.__module__,
                **{key: (GL.glGetString(token) or b'').decode('utf-8', errors='replace')
                   for key, token in (('vendor', GL.GL_VENDOR), ('renderer', GL.GL_RENDERER),
                                      ('version', GL.GL_VERSION))}}
            return self
        except BaseException as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise

    def _preview(self, name):
        from PIL import Image
        Image.fromarray(self.rgb).save(self.output / f'{name}.png')
        self.summary['previews'][name] = {'sequence': self.count - 1,
                                          'timestamp_ns': self.last_stamp}

    def capture(self, phase):
        if self.finished or self.renderer is None:
            raise RuntimeError('camera is not recording')
        time_s = float(self.plant.data.time)
        if not np.isfinite(time_s) or time_s < 0:
            raise ValueError('invalid camera simulation time')
        if self.last_observed_time is not None and time_s < self.last_observed_time:
            raise ValueError('camera simulation clock moved backwards')
        self.last_observed_time = time_s
        if time_s + 1e-9 < self.next_slot / self.config.fps:
            return False
        if self.count >= self.config.max_frames:
            raise RuntimeError('camera frame limit reached before mission completion')
        frame_bytes = self.rgb.nbytes
        if self.writer is not None and self.writer.stats['payload_bytes'] + frame_bytes > self.config.max_payload_bytes:
            raise RuntimeError('camera payload byte limit reached before mission completion')
        stamp = round(time_s * 1e9)
        if self.last_stamp is not None and stamp <= self.last_stamp:
            raise ValueError('camera simulation timestamp did not advance')
        slot = int((time_s + 1e-9) * self.config.fps)
        self.skipped_slots += max(0, slot - self.next_slot)
        render_start = monotonic_ns()
        self.renderer.update_scene(self.plant.data, camera=self.camera_id, scene_option=self.scene_option)
        if self.renderer.scene.ngeom >= self.renderer.scene.maxgeom:
            raise RuntimeError('onboard render geometry capacity exhausted')
        lamp = apply_marker_light(self.plant.model, self.renderer.scene, self.marker_light)
        self.renderer.render(out=self.rgb)
        render_end = monotonic_ns()
        self.latency.add(render_end - render_start)
        data = self.plant.data
        metadata = {'sequence': self.count, 'source_sequence': self.count, 'stream_id': 0,
                    'timestamp_ns': stamp, 'clock_domain': 'mujoco_simulation',
                    'timestamp_semantic': 'simulation_state', 'received_monotonic_ns': render_end,
                    'source_kind': 'simulation', 'driver_flags': 0, 'driver_metadata_available': False,
                    'host_render_started_monotonic_ns': render_start,
                    'host_render_ended_monotonic_ns': render_end,
                    'requested_simulation_timestamp_ns': round(slot * 1e9 / self.config.fps),
                    'flight_phase': str(phase), 'source_version': self.source_metadata,
                    'format': {'fourcc': 'RGB3', 'width': self.config.width, 'height': self.config.height,
                               'stride': self.config.width * 3, 'sizeimage': frame_bytes},
                    'camera': {'name': self.config.name,
                               'position_world_m': data.cam_xpos[self.camera_id].tolist(),
                               'R_world_from_camera': (data.cam_xmat[self.camera_id].reshape(3, 3)
                                                       @ np.diag([1., -1., -1.])).tolist()}}
        if lamp is not None:
            metadata['synthetic_marker_light'] = lamp
            self.summary.setdefault('synthetic_marker_light', dict(lamp))
        # A declared synthetic camera fault must affect the recorded source too,
        # so exact replay sees the same pixels as the online vision consumer.
        if self.frame_effect is not None:
            effect_start = monotonic_ns()
            self.frame_effect(self.rgb, metadata)
            metadata['host_frame_effect_started_monotonic_ns'] = effect_start
            metadata['host_frame_effect_ended_monotonic_ns'] = monotonic_ns()
        if self.writer is not None:
            self.writer.append(self.rgb, metadata)
        self.last_metadata = metadata
        self.digest.update(memoryview(self.rgb))
        self.count += 1
        self.first_stamp = stamp if self.first_stamp is None else self.first_stamp
        self.last_stamp, self.next_slot = stamp, slot + 1
        if self.count == 1:
            self._preview('first')
        if phase == 'HOVER' and 'hover' not in self.summary['previews']:
            self._preview('hover')
        return True

    def finish(self, complete, reason):
        if self.finished:
            return self.summary
        complete = bool(complete and self.count > 0)
        if self.writer is not None:
            self.writer.finish(complete=complete, reason=reason)
            complete = bool(complete and self.writer.stats['complete'])
        if complete:
            self._preview('last')
        self.finished = True
        self.summary.update(passed=complete, complete=complete, reason=str(reason),
                            captured_frames=self.count, recorded_frames=self.count if self.record_raw else 0,
                            skipped_schedule_slots=self.skipped_slots,
                            first_timestamp_ns=self.first_stamp, last_timestamp_ns=self.last_stamp,
                            raw_rgb_sha256=self.digest.hexdigest(), render_latency=self.latency.summary(),
                            writer=self.writer.stats if self.writer is not None else None)
        if not complete and reason == 'completed':
            self.summary['reason'] = 'writer_did_not_complete'
        self._publish()
        return self.summary

    def __exit__(self, kind, error, traceback):
        failure = error
        try:
            if not self.finished:
                self.finish(False, f'{kind.__name__}: {error}' if kind else 'no_explicit_completion')
        except Exception as close_error:
            failure = close_error if failure is None else failure
            if failure is not close_error:
                failure.add_note(f'Camera finalization also failed: {close_error}')
        for close in (lambda: self.writer.finish(complete=False, reason='camera_finalization_failed')
                      if self.writer is not None and not self.writer.closed else None,
                      lambda: self.renderer.close() if self.renderer is not None else None):
            try:
                close()
            except Exception as close_error:
                failure = close_error if failure is None else failure
                if failure is not close_error:
                    failure.add_note(f'Camera cleanup also failed: {close_error}')
        if error is None and failure is not None:
            raise failure

