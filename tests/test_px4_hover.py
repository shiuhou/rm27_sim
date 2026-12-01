"""Admission and scoring gates for the fixed-position, camera-passive SITL run."""
import copy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
from pymavlink.dialects.v20 import common as mavlink

from rm27_sim.autopilot.px4_hover import _configuration, _hover_score, _navigation, _parameters_match


def config():
    return dict(hover_height_m=.6, hover_duration_s=5, max_simulation_s=45, max_wall_s=180,
                max_horizontal_error_m=.1, max_vertical_error_m=.1,
                max_hover_speed_m_s=.15, max_tilt_deg=10, camera={})


def test_navigation_requires_fresh_current_px4_estimates():
    flags = (mavlink.ESTIMATOR_ATTITUDE | mavlink.ESTIMATOR_VELOCITY_HORIZ |
             mavlink.ESTIMATOR_VELOCITY_VERT | mavlink.ESTIMATOR_POS_HORIZ_REL |
             mavlink.ESTIMATOR_POS_VERT_ABS)
    telemetry = dict(local_position=[0, 0, -.6], local_velocity=[0, 0, 0], quaternion=[1, 0, 0, 0],
                     estimator_flags=flags, heartbeat_time=10, local_time=10, attitude_time=10, estimator_time=10)
    assert _navigation(telemetry, 10.1)
    # Actual failed approach: capture serialization rounds the same clock to
    # nanoseconds while PX4 receipt fields retain accumulated float time.
    concurrent = dict(telemetry, heartbeat_time=51.3, local_time=51.3,
                      attitude_time=51.30000000001673, estimator_time=51.3)
    assert _navigation(concurrent, 51.3)
    assert not _navigation(dict(concurrent, attitude_time=51.300000001), 51.3)
    assert not _navigation(dict(concurrent, attitude_time=float('nan')), 51.3)
    assert not _navigation(concurrent, float('inf'))
    for updates in ({'local_time': 9}, {'attitude_time': 11}, {'quaternion': [0, 0, 0, 0]},
                    {'local_position': [0, 0, float('nan')]}, {'estimator_flags': flags & ~mavlink.ESTIMATOR_POS_HORIZ_REL}):
        assert not _navigation(dict(telemetry, **updates), 10.1)


def test_parameter_readback_must_be_complete_and_finite():
    assert _parameters_match({'A': .333333333333, 'B': 2}, {'A': .33333334, 'B': 2})
    assert not _parameters_match({'A': 1, 'B': 2}, {'A': 1})
    assert not _parameters_match({'A': 1}, {'A': float('inf')})
    assert not _parameters_match({'A': 1}, {'A': 2})


def test_hover_gate_scores_ned_height_errors_motion_and_tilt():
    settings = config()
    result = _hover_score([.01, .02, -.59], [0, 0, .01], [1, 0, 0, 0], .6, settings)
    assert result['passed']
    assert result['vertical_error_m'] == pytest.approx(.01)
    assert not _hover_score([0, 0, .6], [0, 0, 0], [1, 0, 0, 0], .6, settings)['passed']
    assert not _hover_score([.11, 0, -.6], [0, 0, 0], [1, 0, 0, 0], .6, settings)['passed']
    assert not _hover_score([0, 0, -.6], [.16, 0, 0], [1, 0, 0, 0], .6, settings)['passed']
    tilt = math.radians(11)
    assert not _hover_score([0, 0, -.6], [0, 0, 0], [math.cos(tilt / 2), math.sin(tilt / 2), 0, 0], .6, settings)['passed']


def test_experiment_configuration_rejects_unbounded_or_invalid_settings():
    valid = config()
    assert _configuration(valid) == valid
    for key, value in [('hover_height_m', True), ('max_wall_s', float('inf')),
                       ('max_simulation_s', 121), ('hover_duration_s', 4),
                       ('hover_height_m', 1.1), ('max_tilt_deg', 26), ('camera', None)]:
        invalid = copy.deepcopy(valid)
        invalid[key] = value
        with pytest.raises(ValueError):
            _configuration(invalid)


def test_fixed_hover_completion_rejects_visual_experiment_and_nonboolean_flag(tmp_path):
    from rm27_sim.autopilot.px4_hover import run_hover
    for flag, experiment in ((1, None), (True, object())):
        with pytest.raises(ValueError, match='passive fixed-position run'):
            run_hover(tmp_path/'absent.mjb', tmp_path/'output', tmp_path/'firmware',
                      config(), finish_after_hover=flag, experiment=experiment)
    assert not (tmp_path/'output').exists()


def test_fixed_waypoints_validate_altitude_bounds_and_reference_speed():
    import numpy as np
    from rm27_sim.autopilot.px4_hover import _fixed_waypoints, _waypoint_reference
    values = dict(config(), fixed_waypoints={'positions_ned_m': [[-.8, 0., -.6], [-.8, .6, -.6]],
                                            'speed_m_s': .25})
    points, speed = _fixed_waypoints(values)
    start = np.array([0., 0., -.6])
    samples = np.array([_waypoint_reference(start, points[0], t, speed) for t in (0, 1, 2, 4, 20)])
    np.testing.assert_allclose(samples[:, 0], [0, -.25, -.5, -.8, -.8])
    np.testing.assert_allclose(samples[:, 2], -.6)
    assert _hover_score(points[1], [0,0,0], [1,0,0,0], .6, values,
                        horizontal_reference=points[1][:2])['passed']
    assert not _hover_score(points[1], [0,0,0], [1,0,0,0], .6, values)['passed']
    for route in ({'positions_ned_m': [], 'speed_m_s': .25},
                  {'positions_ned_m': [[0,0,-.7]], 'speed_m_s': .25},
                  {'positions_ned_m': [[2,1,-.6]], 'speed_m_s': .25},
                  {'positions_ned_m': [[True,0,-.6]], 'speed_m_s': .25},
                  {'positions_ned_m': [[float('nan'),0,-.6]], 'speed_m_s': .25},
                  {'positions_ned_m': [[0,0,-.6]], 'speed_m_s': .5}):
        with pytest.raises(ValueError):
            _fixed_waypoints(dict(values, fixed_waypoints=route))


def test_fixed_waypoints_require_passive_hover_termination_before_output(tmp_path):
    from rm27_sim.autopilot.px4_hover import run_hover
    values = dict(config(), fixed_waypoints={'positions_ned_m': [[.2,0,-.6]], 'speed_m_s': .2})
    with pytest.raises(ValueError, match='without a visual experiment'):
        run_hover(tmp_path/'absent.mjb', tmp_path/'output', tmp_path/'firmware', values)
    assert not (tmp_path/'output').exists()


def camera_config(tmp_path):
    values = dict(config(), scene_config='configs/scene_v2.json')
    values['camera'] = dict(width=64, height=48, fps=10., max_frames=450,
                            max_payload_bytes=450 * 64 * 48 * 3)
    path = tmp_path / 'hover-camera.json'
    path.write_text(json.dumps(values))
    return path


def test_camera_orchestrator_configuration_requires_existing_json_object(tmp_path):
    from rm27_sim.autopilot.px4_camera import load_config
    path = tmp_path / 'missing.json'
    with pytest.raises(FileNotFoundError):
        load_config(path)
    path.write_text('{')
    with pytest.raises(json.JSONDecodeError):
        load_config(path)
    path.write_text('[]')
    with pytest.raises(ValueError, match='JSON object'):
        load_config(path)


@pytest.mark.parametrize('case', ['outer_unknown', 'outer_missing', 'camera_unknown'])
def test_camera_orchestrator_rejects_unknown_or_missing_keys(tmp_path, case):
    from rm27_sim.autopilot.px4_camera import load_config
    path = camera_config(tmp_path)
    values = json.loads(path.read_text())
    if case == 'outer_unknown':
        values['unrecognized'] = 1
    elif case == 'outer_missing':
        values.pop('hover_height_m')
    else:
        values['camera']['unrecognized'] = 1
    path.write_text(json.dumps(values))
    with pytest.raises((ValueError, TypeError)):
        load_config(path)


def test_camera_orchestrator_payload_budget_covers_declared_frames(tmp_path):
    from rm27_sim.autopilot.px4_camera import load_config
    path = camera_config(tmp_path)
    values, camera = load_config(path)
    assert camera.max_payload_bytes == camera.max_frames * camera.width * camera.height * 3
    values['camera']['max_payload_bytes'] -= 1
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match='payload budget'):
        load_config(path)


@pytest.mark.parametrize('updates', [dict(max_wall_s=601), dict(max_simulation_s=8)])
def test_camera_orchestrator_requires_bounded_complete_mission_window(tmp_path, updates):
    from rm27_sim.autopilot.px4_camera import load_config
    path = camera_config(tmp_path)
    values = json.loads(path.read_text())
    values.update(updates)
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match='bounded wall deadline'):
        load_config(path)


@pytest.fixture
def camera_orchestrator():
    pytest.importorskip('rm27_px4_sitl')
    pytest.importorskip('rm27_tracking')
    pytest.importorskip('pyulog')
    from rm27_sim.autopilot.px4_camera import run
    return run


@pytest.mark.parametrize('instance', [-1, 0, 201, True, 1.5])
def test_camera_orchestrator_validates_instance_before_firmware_or_output(tmp_path, monkeypatch,
                                                                        camera_orchestrator, instance):
    monkeypatch.setattr('rm27_px4_sitl.build.verify',
                        lambda *args: pytest.fail('firmware touched before instance validation'))
    output = tmp_path / 'result'
    with pytest.raises(ValueError, match='instance must be an integer in'):
        camera_orchestrator(camera_config(tmp_path), output, tmp_path / 'firmware', instance=instance)
    assert not output.exists()


def test_camera_orchestrator_preserves_existing_output(tmp_path, monkeypatch, camera_orchestrator):
    monkeypatch.setattr('rm27_px4_sitl.build.verify',
                        lambda *args: pytest.fail('firmware touched before output validation'))
    output = tmp_path / 'result'
    output.mkdir()
    marker = output / 'user-evidence.txt'
    marker.write_text('keep this')
    with pytest.raises(FileExistsError):
        camera_orchestrator(camera_config(tmp_path), output, tmp_path / 'firmware')
    assert list(output.iterdir()) == [marker]
    assert marker.read_text() == 'keep this'


def test_camera_orchestrator_reports_missing_optional_dependency(tmp_path, monkeypatch):
    import builtins
    from rm27_sim.autopilot.px4_camera import run
    original_import = builtins.__import__

    def without_sitl(name, *args, **kwargs):
        if name == 'rm27_px4_sitl.build':
            raise ModuleNotFoundError("No module named 'rm27_px4_sitl'")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_sitl)
    output = tmp_path / 'result'
    with pytest.raises(RuntimeError, match='requires rm27-px4-sitl.*README installation'):
        run(camera_config(tmp_path), output, tmp_path / 'firmware')
    assert not output.exists()


def test_camera_hover_cli_missing_config_has_clear_failure(tmp_path, camera_orchestrator):
    output = tmp_path / 'result'
    result = subprocess.run([sys.executable, '-m', 'rm27_sim', 'px4-camera-hover',
                             '--config', str(tmp_path / 'missing.json'), '--output', str(output),
                             '--firmware-source', str(tmp_path / 'firmware')],
                            cwd=Path(__file__).resolve().parents[1], text=True,
                            capture_output=True, timeout=20)
    assert result.returncode == 1
    assert 'PX4 camera hover failed:' in result.stderr and 'No such file' in result.stderr
    assert 'Traceback' not in result.stderr and 'UnboundLocalError' not in result.stderr
    assert not output.exists()


def test_camera_hover_cli_missing_firmware_has_clear_failure(tmp_path, camera_orchestrator):
    output = tmp_path / 'result'
    result = subprocess.run([sys.executable, '-m', 'rm27_sim', 'px4-camera-hover',
                             '--output', str(output), '--firmware-source', str(tmp_path / 'missing-firmware')],
                            cwd=Path(__file__).resolve().parents[1], text=True,
                            capture_output=True, timeout=20)
    assert result.returncode == 1
    assert 'PX4 camera hover failed:' in result.stderr
    assert 'Traceback' not in result.stderr and 'UnboundLocalError' not in result.stderr
    assert not output.exists()


def test_composition_exception_survives_secondary_summary_failure(tmp_path, monkeypatch, camera_orchestrator):
    """Exercise only the failure boundary; no model compilation or flight occurs."""
    from rm27_sim.autopilot import px4_camera
    firmware = tmp_path / 'firmware'
    binary = firmware / 'build/px4_sitl_default/bin/px4'
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b'never executed')
    field = tmp_path / 'field'
    field.mkdir()
    model = field / 'model.xml'
    model.write_text('<mujoco/>')
    monkeypatch.setattr('rm27_px4_sitl.build.verify', lambda source: firmware)
    monkeypatch.setattr('rm27_sim.integration.field.current_field',
                        lambda **kwargs: (model, {}, {'runtime_hashes': {}}))

    def composition_failure(*args, **kwargs):
        raise RuntimeError('injected composition failure')

    monkeypatch.setattr('rm27_sim.integration.field.compose_development', composition_failure)
    publish = px4_camera._publish

    def publication_failure(output, summary):
        if 'failure' in summary:
            raise OSError('secondary publication failure')
        return publish(output, summary)

    monkeypatch.setattr(px4_camera, '_publish', publication_failure)
    output = tmp_path / 'result'
    with pytest.raises(RuntimeError, match='injected composition failure') as caught:
        camera_orchestrator(camera_config(tmp_path), output, firmware)
    assert any('secondary publication failure' in note for note in caught.value.__notes__)
    retained = json.loads((output / 'summary.json').read_text())
    assert retained['passed'] is False and retained['status'] != 'PASS'
    assert retained['original_inputs_unchanged'] is False
    assert not (output / 'flight').exists()
