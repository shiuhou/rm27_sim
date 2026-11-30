"""Fixed-position PX4 SITL hover with an observation-only camera recording."""

from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import mujoco
import numpy as np
from pymavlink.dialects.v20 import common as mavlink


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _configuration(config, *, max_hover_height_m=1):
    required = ('hover_height_m', 'hover_duration_s', 'max_simulation_s', 'max_wall_s',
                'max_horizontal_error_m', 'max_vertical_error_m', 'max_hover_speed_m_s', 'max_tilt_deg')
    for key in required:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if config['hover_duration_s'] < 5 or config['max_simulation_s'] > 120:
        raise ValueError('Require at least five hover seconds and at most 120 simulation seconds')
    if config['hover_height_m'] > max_hover_height_m or config['max_tilt_deg'] > 25:
        raise ValueError(f'This bounded hover experiment is limited to {max_hover_height_m:g} metre(s) and 25 degrees')
    if not isinstance(config.get('camera'), dict):
        raise ValueError('camera configuration is required')
    return dict(config)


def _parameters_match(expected, observed):
    return all(key in observed and math.isfinite(observed[key]) and
               math.isclose(observed[key], value, rel_tol=1e-5, abs_tol=1e-5)
               for key, value in expected.items())


def _navigation(telemetry, timestamp):
    """Only current PX4 observations admit navigation; truth never substitutes."""
    fields = (('heartbeat_time', 1.), ('local_time', .3), ('attitude_time', .3), ('estimator_time', .5))
    if not math.isfinite(timestamp):
        return False
    # The shared recording clock is integer nanoseconds. Compare both ends at
    # that resolution: float accumulation must not make a simultaneous receipt
    # appear to come from the future after capture-time serialization.
    now_ns = round(timestamp * 1e9)
    for key, age in fields:
        receipt = telemetry.get(key, -100)
        if not math.isfinite(receipt) or not 0 <= now_ns-round(receipt*1e9) <= round(age*1e9):
            return False
    position = np.asarray(telemetry.get('local_position', []), float)
    velocity = np.asarray(telemetry.get('local_velocity', []), float)
    quaternion = np.asarray(telemetry.get('quaternion', []), float)
    flags = (mavlink.ESTIMATOR_ATTITUDE | mavlink.ESTIMATOR_VELOCITY_HORIZ |
             mavlink.ESTIMATOR_VELOCITY_VERT | mavlink.ESTIMATOR_POS_HORIZ_REL |
             mavlink.ESTIMATOR_POS_VERT_ABS)
    return bool(position.shape == velocity.shape == (3,) and quaternion.shape == (4,) and
                np.isfinite(np.r_[position, velocity, quaternion]).all() and
                abs(np.linalg.norm(quaternion) - 1) <= .02 and
                telemetry.get('estimator_flags', 0) & flags == flags)


def _hover_score(position, velocity, quaternion, height, config, *, horizontal_reference=(0., 0.)):
    position, velocity, quaternion = map(lambda value: np.asarray(value, float),
                                         (position, velocity, quaternion))
    tilt = math.degrees(math.acos(float(np.clip(1 - 2 * (quaternion[1] ** 2 + quaternion[2] ** 2), -1, 1))))
    result = dict(horizontal_error_m=float(np.linalg.norm(position[:2] - horizontal_reference)),
                  vertical_error_m=float(abs(position[2] + height)),
                  speed_m_s=float(np.linalg.norm(velocity)), tilt_deg=tilt)
    result['passed'] = bool(all(math.isfinite(value) for value in result.values()) and
                            result['horizontal_error_m'] <= config['max_horizontal_error_m'] and
                            result['vertical_error_m'] <= config['max_vertical_error_m'] and
                            result['speed_m_s'] <= config['max_hover_speed_m_s'] and
                            tilt <= config['max_tilt_deg'])
    return result


def _fixed_waypoints(config):
    route = config.get('fixed_waypoints')
    if route is None:
        return None
    if not isinstance(route, dict) or set(route) != {'positions_ned_m', 'speed_m_s'}:
        raise ValueError('fixed_waypoints requires positions_ned_m and speed_m_s')
    positions = route['positions_ned_m']
    speed = route['speed_m_s']
    if (not isinstance(positions, list) or not 1 <= len(positions) <= 8 or
            isinstance(speed, bool) or not isinstance(speed, (int, float)) or
            not math.isfinite(speed) or not 0 < speed <= .4):
        raise ValueError('Require 1–8 fixed waypoints and speed in (0, .4] m/s')
    if any(not isinstance(p, list) or len(p) != 3 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in p) for p in positions):
        raise ValueError('Fixed waypoints must be finite NED vectors')
    points = np.asarray(positions, float)
    if (np.any(np.linalg.norm(points[:, :2], axis=1) > 2) or
            not np.allclose(points[:, 2], -config['hover_height_m'], atol=1e-9, rtol=0)):
        raise ValueError('Fixed waypoints must remain within 2m horizontally at the hover altitude')
    return points, float(speed)


def _waypoint_reference(start, goal, elapsed_s, speed_m_s):
    delta = goal - start
    distance = float(np.linalg.norm(delta))
    fraction = min(1., max(0., elapsed_s) * speed_m_s / distance) if distance else 1.
    return start + fraction * delta


def _ulog_summary(directory):
    logs = sorted(Path(directory).glob('log/**/*.ulg'))
    if not logs:
        raise RuntimeError('PX4 produced no ULog')
    from pyulog import ULog
    results = []
    fused = False
    ev_height_fused = range_height_fused = False
    offboard_armed = False
    transitions = []
    for path in logs:
        parsed = ULog(str(path), message_name_filter_list=['estimator_status_flags', 'vehicle_status'])
        if parsed.file_corruption:
            raise RuntimeError(f'Corrupted ULog: {path}')
        for dataset in parsed.data_list:
            values = dataset.data
            if all(key in values for key in ('cs_ev_pos', 'cs_ev_vel', 'cs_ev_yaw')):
                fused |= bool(np.any(values['cs_ev_pos'] & values['cs_ev_vel'] & values['cs_ev_yaw']))
            if 'cs_ev_hgt' in values:
                ev_height_fused |= bool(np.any(values['cs_ev_hgt']))
            if 'cs_rng_hgt' in values:
                range_height_fused |= bool(np.any(values['cs_rng_hgt']))
            if dataset.name == 'vehicle_status':
                # Constants from the pinned v1.17 VehicleStatus.msg.
                nav, armed = values['nav_state'], values['arming_state']
                offboard_armed |= bool(np.any((nav == 14) & (armed == 2)))
                changes = np.r_[True, (np.diff(nav) != 0) | (np.diff(armed) != 0)]
                transitions.extend(dict(timestamp_s=float(stamp)/1e6, nav_state=int(n), arming_state=int(a))
                                   for stamp, n, a in zip(values['timestamp'][changes], nav[changes], armed[changes]))
        results.append(dict(path=str(path), sha256=_sha256(path), bytes=path.stat().st_size,
                            duration_s=(parsed.last_timestamp - parsed.start_timestamp) / 1e6,
                            duration_semantic='decoded selected-topic span',
                            dropout_count=len(parsed.dropouts)))
    if not fused:
        raise RuntimeError('ULog does not confirm simultaneous external position, velocity and yaw fusion')
    if not offboard_armed:
        raise RuntimeError('ULog does not confirm armed OFFBOARD flight')
    return dict(passed=True, decoded=True, external_position_velocity_yaw_fused=True,
                external_height_fused=ev_height_fused, range_height_fused=range_height_fused,
                armed_offboard_observed=True, mode_transitions=transitions, files=results)


def run_hover(scene, output, firmware_source, config, instance=75, *, experiment=None, finish_after_hover=False):
    """Own PX4 takeoff/hold lifecycle, with an optional scored camera experiment."""
    from rm27_px4_sitl.runtime import Runtime
    from rm27_sim.simulation.micro_plant import MicroPlant
    from rm27_sim.replay.onboard_camera import OnboardRecording

    if type(finish_after_hover) is not bool or (finish_after_hover and experiment is not None):
        raise ValueError('finish_after_hover requires a passive fixed-position run')
    config = _configuration(config, max_hover_height_m=5 if experiment is not None or finish_after_hover else 1)
    route = _fixed_waypoints(config)
    if route is not None and not finish_after_hover:
        raise ValueError('Fixed waypoints require finish_after_hover without a visual experiment')
    scene, output, firmware_source = map(lambda path: Path(path).resolve(), (scene, output, firmware_source))
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    binary = firmware_source / 'build/px4_sitl_default/bin/px4'
    source_commit = subprocess.check_output(['git', '-C', str(firmware_source), 'rev-parse', 'HEAD'], text=True).strip()
    binary_hash = _sha256(binary)
    plant = MicroPlant(scene)
    if experiment is not None:
        experiment.initialize(plant)
    start_height = -float(plant.state()['position'][2]) if experiment is not None or finish_after_hover else 0.
    output.mkdir(parents=True, exist_ok=False)
    px4_output = output / 'px4'
    px4_output.mkdir()
    summary = dict(passed=False, phase='INITIALIZE', scope='headless PX4 SITL fixed takeoff/hover/LAND; no target or image guidance',
                   estimator='MuJoCo truth-generated synthetic ODOMETRY fused by EKF2; not VIO', config=config,
                   scene=str(scene), scene_sha256=_sha256(scene), firmware_source=str(firmware_source),
                   firmware_commit=source_commit, binary_sha256=binary_hash, runner_sha256=_sha256(__file__),
                   px4_runtime_sha256=_sha256(sys.modules[Runtime.__module__].__file__),
                   versions={'mujoco': mujoco.__version__, 'numpy': np.__version__,
                             'rm27_px4_sitl': importlib.metadata.version('rm27-px4-sitl')}, events=[],
                   safety_limits=dict(max_speed_m_s=1., max_tilt_deg=25., max_xy_distance_m=.3,
                                      min_height_m=-.05,
                                      max_height_m=config['hover_height_m'] + .25,
                                      arm_to_liftoff_timeout_s=12., liftoff_to_stabilization_timeout_s=12.,
                                      physical_liftoff_height_m=.08, normal_land_auto_disarm_timeout_s=30.),
                   frame_log_hz=50, frames_written=0, parameters_verified_before_arm=False)
    started = time.monotonic()
    if finish_after_hover:
        summary.update(scope='headless PX4 SITL takeoff and fixed positions; passive camera; no image guidance',
                       initial_height_m=start_height,
                       termination='owned simulation cleanup after final hover; landing NOT_RUN')
    if route is not None:
        summary['safety_limits']['max_xy_distance_m'] = float(np.linalg.norm(route[0][:, :2], axis=1).max()) + .3
        summary['fixed_waypoints'] = dict(passed=False, completed=[])
    if experiment is not None:
        summary.update(scope='headless PX4 SITL simulated-camera experiment; synthetic localization',
                       initial_height_m=start_height,
                       termination='owned simulation cleanup after free-flight scoring; landing NOT_RUN')
        summary['safety_limits']['max_xy_distance_m'] = experiment.max_xy_distance_m
        summary['safety_limits']['min_height_m'] = experiment.min_height_m
    phase = 'INITIALIZE'
    phase_start = float(plant.data.time)
    next_send = next_heartbeat = next_params = next_action = next_frame = 0.
    stable_since = None
    liftoff_time = None
    land_observed = False
    armed_observed = False
    camera = runtime = None
    completed = False
    physical_max = dict(horizontal_error_m=0., vertical_error_m=0., speed_m_s=0., tilt_deg=0.)
    initial_q = np.asarray(plant.state()['quaternion'])
    w, x, y, z = initial_q
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    max_rows = math.ceil(config['max_simulation_s'] * 50) + 2
    waypoint_index = 0
    waypoint_start = np.array([0., 0., -config['hover_height_m']])

    def event(name, **values):
        summary['events'].append(dict(event=name, simulation_s=float(plant.data.time),
                                      host_monotonic_ns=time.monotonic_ns(), **values))

    def transition(new_phase):
        nonlocal phase, phase_start, stable_since
        phase, phase_start, stable_since = new_phase, float(plant.data.time), None
        summary['phase'] = phase
        event('phase', phase=phase)

    try:
        with ExitStack() as resources:
            frames = resources.enter_context((output / 'frames.jsonl').open('x'))
            setpoints = (resources.enter_context((output / 'setpoints.jsonl').open('x'))
                         if finish_after_hover else None)
            options = {'parameter_overrides': config['px4_parameters']} if 'px4_parameters' in config else {}
            runtime = resources.enter_context(Runtime(plant, px4_output, instance=instance,
                                                     source=firmware_source, profile='ekf', **options))
            camera_options = ({'frame_effect': experiment.camera_effect}
                              if experiment is not None else {})
            camera = resources.enter_context(OnboardRecording(plant, output / 'camera', config['camera'],
                {'scene_sha256': summary['scene_sha256'], 'binary_sha256': binary_hash,
                 'runner_sha256': summary['runner_sha256'], 'firmware_commit': source_commit}, **camera_options))
            if experiment is not None:
                camera.summary['scope'] = 'simulated body camera with bounded original-detector consumer'
            event('phase', phase=phase)
            while True:
                if time.monotonic() - started > config['max_wall_s']:
                    raise TimeoutError('Mission wall-clock deadline')
                row = runtime.step(timeout=min(5., max(.1, config['max_wall_s'] - (time.monotonic() - started))))
                timestamp = float(plant.data.time)
                runtime.receive()
                telemetry = runtime.telemetry
                if camera.capture(phase) and experiment is not None:
                    experiment.observe(camera.rgb, camera.last_metadata, telemetry)
                if timestamp > config['max_simulation_s']:
                    raise TimeoutError('Mission simulation deadline')
                if not np.isfinite(np.r_[plant.data.qpos, plant.data.qvel, plant.data.qacc]).all():
                    raise RuntimeError('Nonfinite physics state')
                if timestamp >= next_heartbeat:
                    runtime.heartbeat()
                    next_heartbeat = timestamp + .2
                if phase in ('INITIALIZE', 'TAKEOFF', 'HOVER', 'WAYPOINT', 'VISUAL') and timestamp >= next_send:
                    position = [0., 0., -start_height if phase == 'INITIALIZE' else -config['hover_height_m']]
                    if phase == 'WAYPOINT':
                        position = _waypoint_reference(waypoint_start, route[0][waypoint_index],
                                                       timestamp - phase_start, route[1]).tolist()
                    if phase == 'VISUAL':
                        position, yaw = experiment.setpoint(timestamp, telemetry)
                    if setpoints is not None:
                        setpoints.write(json.dumps(dict(event='setpoint', simulation_s=timestamp,
                            position_ned_m=position, yaw_rad=yaw, command_origin='fixed_waypoint',
                            source_identity=None, observation_fresh=False,
                            host_pre_send_monotonic_ns=time.monotonic_ns())) + '\n')
                    runtime.position(position, yaw=yaw)
                    if setpoints is not None:
                        setpoints.write(json.dumps(dict(event='setpoint_send_completed', simulation_s=timestamp,
                            source_identity=None, host_monotonic_ns=time.monotonic_ns())) + '\n')
                    if phase == 'VISUAL':
                        experiment.published(timestamp)
                    next_send = timestamp + .04
                if phase == 'INITIALIZE' and timestamp >= next_params:
                    runtime.mav.param_request_list_send(runtime.system, 1)
                    next_params = timestamp + 2
                contacts = plant.contacts()
                physical = plant.state()
                scored = _hover_score(physical['position'], physical['velocity'], physical['quaternion'],
                                      config['hover_height_m'], config)
                if armed_observed:
                    if (scored['horizontal_error_m'] > summary['safety_limits']['max_xy_distance_m'] or scored['tilt_deg'] > 25 or
                            scored['speed_m_s'] > 1 or not summary['safety_limits']['min_height_m'] <= -physical['position'][2] <= config['hover_height_m'] + .25):
                        raise RuntimeError('Independent physical flight envelope exceeded')
                if phase == 'TAKEOFF' and -physical['position'][2] - start_height > .1 and contacts:
                    raise RuntimeError('Unexpected contact after liftoff')
                if phase != 'INITIALIZE' and (not _navigation(telemetry, timestamp) or
                        experiment is not None and not experiment.source_timing_valid(telemetry)):
                    raise RuntimeError('PX4 navigation/attitude telemetry is stale or invalid')
                if phase in ('TAKEOFF', 'HOVER', 'WAYPOINT', 'VISUAL') and (not telemetry.get('armed') or telemetry.get('mode') != 'OFFBOARD'):
                    raise RuntimeError('Unexpected PX4 mode or disarm during flight')
                if timestamp >= next_frame:
                    if summary['frames_written'] >= max_rows:
                        raise RuntimeError('Bounded state log exceeded its declared limit')
                    frames.write(json.dumps(dict(simulation_s=timestamp, phase=phase, telemetry=dict(telemetry),
                        physical_state=physical, controls=row['controls'], contacts=contacts), allow_nan=False) + '\n')
                    summary['frames_written'] += 1
                    next_frame += .02
                if phase == 'INITIALIZE':
                    verified = _parameters_match(runtime.expected, runtime.parameters)
                    ground_ready = bool(contacts and scored['speed_m_s'] <= .01 and scored['tilt_deg'] <= 1 and
                                        np.max(np.abs(row['controls'])) < 1e-6 and
                                        np.max(np.abs(plant.data.actuator_force[plant.motors])) < 1e-5)
                    if telemetry.get('armed') and not summary['parameters_verified_before_arm']:
                        raise RuntimeError('PX4 armed before parameter readbacks were verified')
                    if verified and not summary['parameters_verified_before_arm']:
                        summary['parameters_verified_before_arm'] = True
                        event('parameters_verified', count=len(runtime.expected))
                    if verified and ground_ready and _navigation(telemetry, timestamp) and timestamp >= 2 and timestamp >= next_action:
                        next_action = timestamp + 1
                        if telemetry.get('mode') != 'OFFBOARD':
                            runtime.mode('OFFBOARD')
                        elif not telemetry.get('armed'):
                            summary['ground_readiness_before_arm'] = dict(simulation_s=timestamp, contacts=contacts,
                                speed_m_s=scored['speed_m_s'], tilt_deg=scored['tilt_deg'], zero_motor_outputs=True)
                            runtime.command(mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
                            event('arm_requested')
                    if verified and telemetry.get('armed') and telemetry.get('mode') == 'OFFBOARD':
                        armed_observed = True
                        event('armed_confirmed')
                        transition('TAKEOFF')
                    elif timestamp - phase_start > 20:
                        raise TimeoutError('PX4 initialization or parameter verification timeout')
                elif phase == 'TAKEOFF':
                    if liftoff_time is None and -physical['position'][2] - start_height > .08 and not contacts:
                        liftoff_time = timestamp
                        summary['liftoff'] = dict(simulation_s=timestamp,
                            since_armed_confirmation_s=timestamp - phase_start,
                            physical_height_m=-physical['position'][2], contacts=0,
                            source='independent MuJoCo physical state; not image or PX4 takeoff-state inference')
                        event('physical_liftoff', physical_height_m=-physical['position'][2],
                              since_armed_confirmation_s=timestamp - phase_start)
                    measured = _hover_score(telemetry['local_position'], telemetry['local_velocity'],
                                             telemetry['quaternion'], config['hover_height_m'], config)
                    if measured['passed'] and scored['passed'] and not contacts:
                        stable_since = timestamp if stable_since is None else stable_since
                        if timestamp - stable_since >= .5:
                            if experiment is not None:
                                experiment.release_support(plant)
                                event('hangar_top_clearance_verified' if experiment.scene.get('start_mode') == 'hangar_top'
                                      else 'setup_support_removed', state_reset=False)
                            transition('HOVER')
                    else:
                        stable_since = None
                    if liftoff_time is None and timestamp - phase_start > 12:
                        raise TimeoutError('Arm-to-physical-liftoff timeout')
                    if liftoff_time is not None and timestamp - liftoff_time > 12:
                        raise TimeoutError('Physical-liftoff-to-stabilization timeout')
                elif phase == 'HOVER':
                    measured = _hover_score(telemetry['local_position'], telemetry['local_velocity'],
                                             telemetry['quaternion'], config['hover_height_m'], config)
                    if not measured['passed'] or not scored['passed'] or contacts:
                        raise RuntimeError('Continuous hover acceptance gate failed')
                    for key in physical_max:
                        physical_max[key] = max(physical_max[key], scored[key])
                    if timestamp - phase_start >= config['hover_duration_s']:
                        summary['hover'] = dict(passed=True, continuous_duration_s=timestamp - phase_start,
                                                independent_physical_max=physical_max)
                        if route is not None:
                            transition('WAYPOINT')
                            event('fixed_waypoint_start', index=waypoint_index,
                                  position_ned_m=route[0][waypoint_index].tolist())
                            continue
                        if finish_after_hover:
                            completed = True
                            event('fixed_hover_complete', landing='NOT_RUN')
                            break
                        if experiment is not None:
                            experiment.start(timestamp, telemetry)
                            event('vision_segment_start', initialization_excluded=True)
                            transition('VISUAL')
                            continue
                        runtime.land()
                        event('normal_LAND_requested')
                        transition('LAND')
                        next_action = timestamp + 1
                elif phase == 'WAYPOINT':
                    if contacts:
                        raise RuntimeError('Unexpected contact during fixed waypoint flight')
                    goal = route[0][waypoint_index]
                    measured_goal = _hover_score(telemetry['local_position'], telemetry['local_velocity'],
                        telemetry['quaternion'], config['hover_height_m'], config, horizontal_reference=goal[:2])
                    physical_goal = _hover_score(physical['position'], physical['velocity'], physical['quaternion'],
                        config['hover_height_m'], config, horizontal_reference=goal[:2])
                    reference_done = timestamp - phase_start >= float(np.linalg.norm(goal - waypoint_start)) / route[1]
                    if reference_done and measured_goal['passed'] and physical_goal['passed']:
                        stable_since = timestamp if stable_since is None else stable_since
                        required_hold = config['hover_duration_s'] if waypoint_index == len(route[0]) - 1 else 1.
                        if timestamp - stable_since >= required_hold:
                            result = dict(index=waypoint_index, position_ned_m=goal.tolist(),
                                          continuous_hold_s=timestamp-stable_since,
                                          physical_error=physical_goal, px4_error=measured_goal)
                            summary['fixed_waypoints']['completed'].append(result)
                            event('fixed_waypoint_complete', **result)
                            if waypoint_index == len(route[0]) - 1:
                                summary['fixed_waypoints']['passed'] = True
                                completed = True
                                break
                            waypoint_start = goal.copy()
                            waypoint_index += 1
                            transition('WAYPOINT')
                            event('fixed_waypoint_start', index=waypoint_index,
                                  position_ned_m=route[0][waypoint_index].tolist())
                    else:
                        stable_since = None
                elif phase == 'VISUAL':
                    if contacts:
                        raise RuntimeError('Contact during visual free-flight experiment')
                    if experiment.evaluate(timestamp, telemetry, physical, plant):
                        event('visual_segment_complete', **experiment.acceptance_result())
                        completed = True
                        break
                elif phase == 'LAND':
                    land_observed |= telemetry.get('mode') == 'LAND' and telemetry.get('armed') is True
                    if not telemetry.get('armed'):
                        ack = telemetry.get('command_ack', {}).get(mavlink.MAV_CMD_NAV_LAND, {})
                        if (not land_observed or ack.get('result') != mavlink.MAV_RESULT_ACCEPTED or
                                telemetry.get('landed_state') != mavlink.MAV_LANDED_STATE_ON_GROUND or
                                not 0 <= timestamp - telemetry.get('landed_time', -100) <= .3):
                            raise RuntimeError('No accepted normal LAND and fresh automatic disarm confirmation')
                        summary['normal_land_auto_disarm'] = True
                        event('automatic_disarm_confirmed')
                        transition('POST')
                    elif telemetry.get('mode') != 'LAND' and timestamp >= next_action:
                        runtime.land()
                        next_action = timestamp + 1
                    # The existing profile crawls at .05 m/s near the ground.
                    # Include descent, normal thrust decay and automatic disarm.
                    if timestamp - phase_start > summary['safety_limits']['normal_land_auto_disarm_timeout_s']:
                        raise TimeoutError('Normal LAND/automatic disarm timeout')
                elif phase == 'POST':
                    stopped = np.max(np.abs(row['controls'])) < 1e-6 and np.max(np.abs(plant.data.actuator_force[plant.motors])) < 1e-5
                    if (telemetry.get('armed') or not contacts or scored['speed_m_s'] > .01 or
                            scored['horizontal_error_m'] > config['max_horizontal_error_m'] or
                            abs(physical['position'][2]) > .08 or scored['tilt_deg'] > config['max_tilt_deg'] or
                            np.max(np.abs(row['controls'])) >= 1e-6):
                        raise RuntimeError('Post-disarm physical rest gate failed')
                    if timestamp - phase_start >= 1:
                        if not stopped:
                            raise RuntimeError('Motor force failed to settle after automatic disarm')
                        event('complete')
                        completed = True
                        break
            summary['parameter_readbacks'] = dict(runtime.parameters)
            summary['expected_parameters'] = dict(runtime.expected)
            # Stop only the owned process so its ULog is flushed before acceptance;
            # the camera context stays open until the complete result is known.
            runtime.close()
            summary['ulog'] = _ulog_summary(px4_output)
            if config.get('px4_parameters', {}).get('EKF2_RNG_CTRL') == 0 and (
                    not summary['ulog']['external_height_fused'] or summary['ulog']['range_height_fused']):
                raise RuntimeError('ULog does not confirm the declared EV-only height fusion')
            camera.finish(complete=True, reason='completed')
            summary['passed'] = bool(completed and camera.summary['passed'])
    except (Exception, KeyboardInterrupt) as exc:
        summary['failure'] = f'{type(exc).__name__}: {exc}'
        if runtime is not None:
            summary['parameter_readbacks'] = dict(runtime.parameters)
            summary['expected_parameters'] = dict(getattr(runtime, 'expected', {}))
        event('failed', reason=summary['failure'])
    finally:
        if camera is not None:
            summary['camera'] = dict(camera.summary)
        if experiment is not None:
            summary['visual_experiment'] = experiment.summary
        summary.update(elapsed_wall_s=time.monotonic() - started, simulation_s=float(plant.data.time))
        (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary
