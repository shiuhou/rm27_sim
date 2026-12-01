"""Lossless camera-data fixture from the verified, stationary development arena."""
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import resource
import subprocess
from time import monotonic_ns, process_time_ns

import mujoco
import numpy as np

from rm27_sim.integration.field import current_field
from rm27_sim.paths import ROOT
from .io import write_json

DEFAULT_CONFIG = ROOT / 'configs/camera_recording.json'


@dataclass(frozen=True)
class CameraRecordingConfig:
    width: int = 640
    height: int = 480
    fps: float = 30.0
    frames: int = 300
    max_payload_bytes: int = 512 * 1024 * 1024
    distance_scale: float = 1.5
    elevation_deg: float = -30.0
    azimuth_start_deg: float = 135.0
    azimuth_end_deg: float = 165.0

    def __post_init__(self):
        for name in ('width', 'height', 'frames', 'max_payload_bytes'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if self.width > 65535 or self.height > 65535:
            raise ValueError('width and height must fit the recording schema (<=65535)')
        if self.frames > 2**32:
            raise ValueError('frames exceeds the recording source-sequence range')
        for name in ('fps', 'distance_scale', 'elevation_deg', 'azimuth_start_deg', 'azimuth_end_deg'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'{name} must be finite numeric data')
        if not 0 < self.fps <= 1e9 or self.distance_scale <= 0:
            raise ValueError('fps must be in (0, 1e9] and distance_scale must be positive')
        if not -90 < self.elevation_deg < 90:
            raise ValueError('elevation_deg must be between -90 and 90 degrees')
        if not math.isfinite(self.frames * 1e9 / self.fps):
            raise ValueError('recording duration must be finite at nanosecond resolution')


def _publish_summary(output, summary):
    """Keep the previous incomplete summary if final publication fails."""
    temporary = output / '.summary.tmp'
    write_json(temporary, summary)
    temporary.replace(output / 'summary.json')


def record_camera(config_path, output_path):
    """Record synchronous RGB3 frames; return a failed summary on a byte limit.

    Other acquisition/storage errors leave an incomplete recording and summary,
    then propagate. No simulation stepping, device access or controller is used.
    The optional tracking dependency is imported only when this command runs.
    """
    try:
        from rm27_tracking.recording import RecordingWriter, DEFAULT_MAX_FRAME_BYTES
        from rm27_tracking.replay import sha256_file
        from rm27_tracking.runtime import Latencies, rss_bytes
    except ImportError as exc:
        raise RuntimeError('record-camera requires the validated rm27-tracking wheel; '
                           'install it in this Python environment with python -m pip install /path/to/rm27_tracking-0.3.0-py3-none-any.whl') from exc

    config_path, output = Path(config_path).resolve(), Path(output_path).resolve()
    config_bytes = config_path.read_bytes()
    values = json.loads(config_bytes)
    if not isinstance(values, dict):
        raise ValueError('camera recording configuration must be a JSON object')
    config = CameraRecordingConfig(**values)
    frame_bytes = config.width * config.height * 3
    if frame_bytes > DEFAULT_MAX_FRAME_BYTES:
        raise ValueError('rendered frame exceeds the shared replay memory limit')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    field_path, field_config, manifest = current_field()
    # All preflight checks precede output ownership. Field verification hashes
    # the original source assets, rather than trusting a directory or Git name.
    if field_path.parent == output or field_path.parent in output.parents:
        raise ValueError('output must be outside the source field asset directory')
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    code_files = (Path(__file__), ROOT / 'rm27_sim/integration/field.py', ROOT / 'rm27_sim/__main__.py')
    code_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in code_files}
    try:
        revision = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                           text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None  # Source archives remain usable; content hashes identify the code.
    versions = {'python': platform.python_version(), 'mujoco': mujoco.__version__,
                'numpy': np.__version__, 'rm27_tracking': importlib.metadata.version('rm27-tracking')}
    source_version = {'field_source_commit': field_config.get('source_commit'),
                      'field_manifest_sha256': field_config.get('manifest_sha256'),
                      'sim_revision': revision, 'recorder_sha256': code_hashes[str(Path(__file__).relative_to(ROOT))],
                      'mujoco': versions['mujoco'], 'rm27_tracking': versions['rm27_tracking']}
    started, cpu_started = monotonic_ns(), process_time_ns()
    rss_before = rss_bytes()
    model_load_started = monotonic_ns()
    model = mujoco.MjModel.from_xml_path(str(field_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    model_load_elapsed_s = (monotonic_ns() - model_load_started) / 1e9
    initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
    model.vis.global_.offwidth = max(config.width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(config.height, model.vis.global_.offheight)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = model.stat.center
    camera.distance = float(model.stat.extent) * config.distance_scale
    if not math.isfinite(camera.distance) or camera.distance <= 0:
        raise ValueError('camera distance must be finite and positive')
    camera.elevation = config.elevation_deg
    # Size explicitly: the current arena exceeds Renderer default max_geom.
    max_geom = max(10000, model.ngeom + model.nsite + model.nbody + 1000)
    output.mkdir(parents=True, exist_ok=False)
    summary = {'passed': False, 'complete': False, 'reason': 'recording_in_progress',
               'scope': 'headless rendering of a stationary arena; camera-data verification only',
               'config': asdict(config), 'config_sha256': config_sha256,
               'versions': versions, 'source_code_sha256': code_hashes,
               'source': {'field_path': str(field_path), 'configuration': field_config,
                          'runtime_sha256': manifest.get('runtime_hashes', {})},
               'rendered_frames': 0, 'recorded_frames': 0, 'max_render_geoms': max_geom,
               'scene_geoms': model.ngeom, 'model_load_elapsed_s': model_load_elapsed_s,
               'original_inputs_unchanged': False, 'scene_state_unchanged': False,
               'clock_semantic': 'simulation render schedule, not exposure or a host clock',
               'camera_pose_convention': 'p_world = R_world_from_camera @ p_camera + position_world_m; camera right/down/forward',
               'recording': 'recording/manifest.json',
               'completion_semantic': 'application writes completed; disk durability is not guaranteed'}
    render_latency = Latencies()
    digest = hashlib.sha256()
    writer = None
    recording_started = None
    failure = None
    _publish_summary(output, summary)
    try:
        writer = RecordingWriter(output / 'recording', config.max_payload_bytes)
        rgb = np.empty((config.height, config.width, 3), dtype=np.uint8)
        format_info = {'fourcc': 'RGB3', 'width': config.width, 'height': config.height,
                       'stride': config.width * 3, 'sizeimage': frame_bytes}
        preview_indices = {'first': 0, 'middle': config.frames // 2, 'last': config.frames - 1}
        with mujoco.Renderer(model, height=config.height, width=config.width, max_geom=max_geom) as renderer:
            from OpenGL import GL
            summary['render_environment'] = {
                'backend': mujoco.GLContext.__module__,
                **{name: (GL.glGetString(token) or b'').decode('utf-8', errors='replace')
                   for name, token in (('vendor', GL.GL_VENDOR), ('renderer', GL.GL_RENDERER), ('version', GL.GL_VERSION))}}
            recording_started = monotonic_ns()
            for sequence in range(config.frames):
                if writer.stats['payload_bytes'] + frame_bytes > config.max_payload_bytes:
                    summary['reason'] = 'payload_byte_limit'
                    break
                timestamp_ns = round(sequence * 1e9 / config.fps)
                data.time = timestamp_ns / 1e9
                camera.azimuth = config.azimuth_start_deg + (
                    config.azimuth_end_deg - config.azimuth_start_deg) * sequence / config.frames
                render_started = monotonic_ns()
                renderer.update_scene(data, camera=camera)
                if renderer.scene.ngeom >= max_geom:
                    raise RuntimeError('render scene geometry capacity was exhausted')
                summary['rendered_scene_geoms'] = renderer.scene.ngeom
                # Reuse this one owned buffer only after the synchronous append.
                renderer.render(out=rgb)
                render_ended = monotonic_ns()
                render_latency.add(render_ended - render_started)
                summary['rendered_frames'] += 1
                gl_camera = renderer.scene.camera[0]
                forward, up = np.asarray(gl_camera.forward), np.asarray(gl_camera.up)
                pose = {'lookat': camera.lookat.tolist(), 'distance': float(camera.distance),
                        'azimuth_deg': float(camera.azimuth), 'elevation_deg': float(camera.elevation),
                        'position_world_m': np.mean([c.pos for c in renderer.scene.camera], axis=0).tolist(),
                        'R_world_from_camera': np.column_stack((np.cross(forward, up), -up, forward)).tolist()}
                metadata = {'sequence': sequence, 'source_sequence': sequence, 'stream_id': 0,
                            'timestamp_ns': timestamp_ns, 'clock_domain': 'mujoco_simulation',
                            'timestamp_semantic': 'render_schedule', 'received_monotonic_ns': render_ended,
                            'driver_flags': 0, 'driver_metadata_available': False,
                            'source_kind': 'simulation', 'format': format_info, 'camera': pose,
                            'host_render_started_monotonic_ns': render_started,
                            'host_render_ended_monotonic_ns': render_ended,
                            'source_version': source_version}
                writer.append(rgb, metadata)
                summary['recorded_frames'] += 1
                digest.update(memoryview(rgb))
                for name, index in preview_indices.items():
                    if sequence == index:
                        from PIL import Image
                        Image.fromarray(rgb).save(output / f'{name}.png')
            summary['recording_elapsed_s'] = (monotonic_ns() - recording_started) / 1e9
        # Recheck every runtime asset and both configurations before completion.
        checked_path, checked_config, checked_manifest = current_field()
        if (checked_path != field_path or checked_config != field_config or checked_manifest != manifest or
                sha256_file(config_path) != config_sha256):
            raise ValueError('source field or camera configuration changed during recording')
        summary['original_inputs_unchanged'] = True
        summary['scene_state_unchanged'] = bool(np.array_equal(data.qpos, initial_qpos) and
                                                np.array_equal(data.qvel, initial_qvel))
        if not summary['scene_state_unchanged']:
            raise RuntimeError('stationary scene state changed during rendering')
        complete = summary['recorded_frames'] == config.frames
        reason = 'completed' if complete else summary['reason']
        # Persist a failed run snapshot before finalizing raw-record completeness.
        # A full raw payload can remain valid if later summary publication fails;
        # the retained run summary still says passed=False and the command fails.
        summary['writer'] = writer.stats
        _publish_summary(output, summary)
        writer.finish(complete=complete, reason=reason)
        summary.update(passed=complete, complete=complete, reason=reason)
    except BaseException as exc:
        failure = exc
        summary.update(passed=False, complete=False, reason=f'{type(exc).__name__}: {exc}')
        if writer is not None and not writer.closed:
            try:
                writer.finish(complete=False, reason=summary['reason'])
            except Exception as close_exc:
                summary['finalization_error'] = f'{type(close_exc).__name__}: {close_exc}'
        raise
    finally:
        elapsed = (monotonic_ns() - started) / 1e9
        summary.update(elapsed_s=elapsed, cpu_utilization_percent=(process_time_ns() - cpu_started) / 1e9 / elapsed * 100,
                       rss={'before_bytes': rss_before, 'after_bytes': rss_bytes(),
                            'process_high_water_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024},
                       render_latency=render_latency.summary(), raw_rgb_sha256=digest.hexdigest())
        if writer is not None:
            summary['writer'] = writer.stats
        recording_elapsed = summary.get('recording_elapsed_s')
        summary['recording_fps'] = summary['recorded_frames'] / recording_elapsed if recording_elapsed else None
        try:
            _publish_summary(output, summary)
        except OSError as exc:
            if failure is None:
                raise
            if hasattr(failure, 'add_note'):
                failure.add_note(f'Run summary publication also failed: {exc}')
    return summary
