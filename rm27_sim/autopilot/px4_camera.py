"""Compose the reviewed arena, run fixed PX4 hover, and replay its passive camera."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time

from rm27_sim.paths import ROOT


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _publish(output, summary):
    temporary = output / '.summary.tmp'
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    temporary.replace(output / 'summary.json')


def load_config(path):
    from .px4_hover import _configuration
    from rm27_sim.replay.onboard_camera import CameraConfig
    values = json.loads(Path(path).read_text())
    if not isinstance(values, dict):
        raise ValueError('PX4 camera hover configuration must be a JSON object')
    keys = {'scene_config', 'hover_height_m', 'hover_duration_s', 'max_simulation_s', 'max_wall_s',
            'max_horizontal_error_m', 'max_vertical_error_m', 'max_hover_speed_m_s', 'max_tilt_deg', 'camera'}
    if set(values) != keys:
        raise ValueError(f'PX4 camera hover configuration keys must be {sorted(keys)}')
    if not isinstance(values['scene_config'], str) or not values['scene_config']:
        raise ValueError('scene_config must be a configuration path')
    _configuration(values)
    if values['max_wall_s'] > 600 or values['max_simulation_s'] <= values['hover_duration_s'] + 3:
        raise ValueError('Require a bounded wall deadline <=600s and time for takeoff and landing')
    camera = CameraConfig(**values['camera'])
    if camera.max_frames * camera.width * camera.height * 3 > camera.max_payload_bytes:
        raise ValueError('camera payload budget must cover its declared maximum frames')
    return values, camera


def run(config_path, output_path, firmware_source, instance=75):
    """No hardware, image feedback, target selection or route control is involved."""
    try:
        from rm27_px4_sitl.build import verify
        from rm27_tracking.pipeline import ProcessingConfig
        from rm27_tracking.replay import run as replay
        import pyulog  # The actual flight's ULog is part of acceptance.
    except ImportError as exc:
        raise RuntimeError('px4-camera-hover requires rm27-px4-sitl, the validated rm27-tracking '
                           'wheel and pyulog in this Python environment; see README installation commands') from exc
    from .px4_hover import run_hover
    from rm27_sim.integration.field import compose_development, current_field
    import mujoco

    config_path, output = Path(config_path).resolve(), Path(output_path).resolve()
    values, camera = load_config(config_path)
    if type(instance) is not int or not 1 <= instance <= 200:
        raise ValueError('instance must be an integer in [1, 200] for local SITL ports')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    firmware_source = verify(firmware_source)
    binary = firmware_source / 'build/px4_sitl_default/bin/px4'
    if not binary.is_file():
        raise FileNotFoundError(f'Build the pinned PX4 SITL binary first: {binary}')
    scene_config = (ROOT / values['scene_config']).resolve()
    scene_values = json.loads(scene_config.read_text())
    drone_config = (ROOT / scene_values['drone_config']).resolve()
    drone_values = json.loads(drone_config.read_text())
    field_path, field_config, field_manifest = current_field(config=ROOT / scene_values['field']['config'])
    if field_path.parent == output or field_path.parent in output.parents:
        raise ValueError('output must be outside the source field assets')
    config_paths = (config_path, scene_config, drone_config, ROOT / scene_values['field']['config'])
    input_hashes = {str(path): _hash(path) for path in config_paths}
    code_paths = ('rm27_sim/__main__.py', 'rm27_sim/autopilot/px4_camera.py',
                  'rm27_sim/autopilot/px4_hover.py', 'rm27_sim/replay/onboard_camera.py',
                  'rm27_sim/integration/field.py', 'rm27_sim/simulation/micro_plant.py')
    code_hashes = {name: _hash(ROOT / name) for name in code_paths}
    revision = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    summary = {'passed': False, 'status': 'IN_PROGRESS',
               'scope': 'headless PX4 SITL fixed takeoff, hover and LAND; passive camera only',
               'config': values, 'input_config_sha256': input_hashes, 'sim_revision': revision,
               'source_code_sha256': code_hashes, 'original_inputs_unchanged': False,
               'versions': {'python': platform.python_version(), 'mujoco': mujoco.__version__,
                            **{key: importlib.metadata.version(key) for key in
                               ('rm27-tracking', 'rm27-px4-sitl', 'pyulog', 'pymavlink')}},
               'field': {'path': str(field_path), 'configuration': field_config,
                         'runtime_sha256': field_manifest['runtime_hashes']},
               'hardware_validation': 'NOT_RUN', 'visual_navigation': 'NOT_RUN'}
    _publish(output, summary)
    failure = None
    try:
        load_started = time.monotonic()
        composed = compose_development(scene_values, drone_values, output / 'scene',
                                       camera=camera.xml_attributes('drone_1'), save_compiled=True)
        summary.update(composition=composed, model_compile_wall_s=time.monotonic() - load_started)
        _publish(output, summary)
        flight = run_hover(composed['compiled_model'], output / 'flight', firmware_source, values, instance)
        summary['flight'] = flight
        if not flight['passed']:
            raise RuntimeError(f"PX4 hover failed: {flight.get('failure', flight['phase'])}")
        replay_summary = replay(output / 'flight/camera/recording/manifest.json', output / 'replay',
                                ProcessingConfig(fps=camera.fps, width=320, height=240, grayscale=True))
        summary['replay'] = replay_summary
        if not replay_summary['passed'] or replay_summary['frame_count'] != flight['camera']['recorded_frames']:
            raise RuntimeError('Shared replay did not process every recorded camera frame')
        checked_path, checked_config, checked_manifest = current_field(config=ROOT / scene_values['field']['config'])
        if (checked_path != field_path or checked_config != field_config or checked_manifest != field_manifest or
                any(_hash(Path(path)) != digest for path, digest in input_hashes.items()) or
                any(_hash(ROOT / name) != digest for name, digest in code_hashes.items())):
            raise ValueError('Source assets, configuration or code changed during the experiment')
        summary.update(passed=True, status='PASS', original_inputs_unchanged=True)
    except (Exception, KeyboardInterrupt) as exc:
        failure = exc
        summary.update(passed=False, status='FAIL', failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        summary['elapsed_wall_s'] = time.monotonic() - started
        try:
            _publish(output, summary)
        except OSError as exc:
            if failure is None:
                raise
            failure.add_note(f'Experiment summary publication also failed: {exc}')
    return summary
