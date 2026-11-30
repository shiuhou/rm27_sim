"""Admission and scoring gates for the fixed-position, camera-passive SITL run."""
import copy
import math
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
