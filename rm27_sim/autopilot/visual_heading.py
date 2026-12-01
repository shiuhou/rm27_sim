"""Rendered RGB observations drive a bounded PX4 SITL heading experiment."""
from contextlib import ExitStack
from dataclasses import dataclass
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import time

import mujoco
import numpy as np

from rm27_sim.paths import ROOT
from rm27_sim.replay.onboard_camera import CameraConfig
from .px4_hover import _hover_score, _navigation, _sha256, run_hover


def rotation(quaternion):
    q = np.asarray(quaternion, float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > .02:
        raise ValueError('Expected a finite unit WXYZ quaternion')
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def rate_limited_yaw(yaw_rad, goal_yaw_rad, max_yaw_rate_rad_s, elapsed_s):
    """Move toward the shortest angular goal by at most rate times elapsed."""
    if (not all(math.isfinite(value) for value in
                (yaw_rad, goal_yaw_rad, max_yaw_rate_rad_s, elapsed_s)) or
            max_yaw_rate_rad_s < 0 or elapsed_s < 0):
        raise ValueError('Yaw step requires finite angles and nonnegative rate and elapsed time')
    limit = max_yaw_rate_rad_s * elapsed_s
    return wrap(yaw_rad + float(np.clip(wrap(goal_yaw_rad-yaw_rad), -limit, limit)))


def pixel_heading(center, camera, quaternion):
    """Source pixel -> declared mount -> FRD -> estimated local NED bearing."""
    width, height = camera.width, camera.height
    point = np.asarray(center, float)
    if point.shape != (2,) or not np.isfinite(point).all() or not (0 <= point[0] < width and 0 <= point[1] < height):
        raise ValueError('Image measurement lies outside its source image')
    focal = height / (2 * math.tan(math.radians(camera.vertical_fov_degrees) / 2))
    x, y = (point - [(width-1)/2, (height-1)/2]) / focal
    right, up = np.asarray(camera.xyaxes, float).reshape(2, 3)
    ray_flu = x * right - y * up - np.cross(right, up)
    ray_ned = rotation(quaternion) @ (ray_flu * [1, -1, -1])
    if np.linalg.norm(ray_ned[:2]) < 1e-6:
        raise ValueError('Image ray has no horizontal bearing')
    return math.atan2(ray_ned[1], ray_ned[0])


@dataclass(frozen=True)
class VisualMeasurement:
    """One admitted image-space observation in the MuJoCo simulation clock."""
    stream_id: int
    source_sequence: int
    timestamp_ns: int
    expires_at_ns: int
    pixel: tuple[float, float]

    @property
    def identity(self):
        return self.stream_id, self.source_sequence


def admit_measurement(result, now_s, max_age_s, camera):
    """Return a typed measurement or a stable reason without inventing a target."""
    try:
        metadata, estimate = result['metadata'], result['estimate']
        if (metadata['clock_domain'] != 'mujoco_simulation' or
                metadata['timestamp_semantic'] != 'simulation_state' or
                metadata['source_kind'] != 'simulation'):
            return None, 'incompatible_source_clock'
        epoch, sequence, stamp = (metadata[key] for key in
                                  ('stream_id', 'source_sequence', 'timestamp_ns'))
        if any(type(value) is not int or value < 0 for value in (epoch, sequence, stamp)):
            return None, 'invalid_source_identity'
        if (not math.isfinite(now_s) or not math.isfinite(max_age_s) or max_age_s < 0):
            return None, 'invalid_time'
        age_ns = round(now_s * 1e9) - stamp
        max_age_ns = round(max_age_s * 1e9)
        if age_ns < 0:
            return None, 'future_observation'
        if age_ns > max_age_ns:
            return None, 'stale_observation'
        image = metadata['format']
        if (image['width'] != camera.width or image['height'] != camera.height or
                image['fourcc'] != 'RGB3'):
            return None, 'incompatible_image_frame'
        measurement, stream = estimate['pixel_measurement'], estimate['rgb_stream']
        stamp_us = stamp // 1000
        if (stream.get('stream_epoch') != epoch or
                stream.get('source_sequence') != sequence or
                stream.get('simulation_timestamp_us') != stamp_us or
                measurement.get('source_sequence') != sequence or
                measurement.get('timestamp_us') != stamp_us):
            return None, 'source_identity_mismatch'
        if (measurement.get('source_width') != camera.width or
                measurement.get('source_height') != camera.height or
                measurement.get('timestamp_source') != 'simulation_time_us'):
            return None, 'incompatible_measurement_frame'
        if (not all(measurement.get(name) is True for name in
                    ('valid', 'new_measurement', 'tracker_confirmed', 'source_metadata_valid')) or
                measurement.get('selected_count') != 1 or
                measurement.get('center', {}).get('valid') is not True):
            return None, 'target_unavailable'
        point = measurement['center']['x'], measurement['center']['y']
        if (any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                not math.isfinite(value) for value in point) or
                not (0 <= point[0] < camera.width and 0 <= point[1] < camera.height)):
            return None, 'invalid_pixel'
        return VisualMeasurement(epoch, sequence, stamp, stamp + max_age_ns,
                                 tuple(map(float, point))), None
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return None, 'malformed_observation'


def measured_pixel(result, now_s, max_age_s, camera):
    """Public pixel-or-None adapter over the simulation observation contract."""
    measurement, _ = admit_measurement(result, now_s, max_age_s, camera)
    return list(measurement.pixel) if measurement is not None else None


class VisualHeading:
    """Experiment-specific observation policy; PX4 owns all motor control."""
    def __init__(self, config, scene, observer, log):
        self.config, self.scene, self.observer, self.log = config, scene, observer, log
        self.camera = CameraConfig(**config['camera'])
        self.settings = config['visual']
        self.stress = self.settings.get('stress')
        self.mode = self.settings['mode']
        self.landmark_source = self.settings.get('landmark_source', 'simulation_fixture')
        self.max_xy_distance_m = 3. if self.mode == 'standoff' else .3
        self.min_height_m = -.05
        self.started = self.stable_since = self.last_command_s = None
        self.last_identity = self.last_source_s = self.goal_yaw = None
        self.yaw = 0.
        self.position = np.array([0., 0., -config['hover_height_m']])
        self.last_result = None
        self.last_measurement = None
        self.origin = self.goal_position = None
        self.last_log_s = -1.
        self.resources_started = None
        self.stress_scores = []
        self.recovery_since = None
        self.summary = dict(passed=False, mode=self.mode, source_kind='simulation_fixture',
            localization='truth-generated ODOMETRY fused by PX4; not VIO',
            range_source='declared static landmark map + PX4 estimate' if self.mode == 'standoff' else 'not used',
            source_age_contract='monotonic PX4 publication stamps + accepted receipt age; absolute source-to-host age unverified',
            accepted_measurements=0, rejected_measurements=0, rejection_reasons={}, setpoints=0, support_removed=False, setup_clear=False,
            max_pending_frames=1, native_field_qualification=False, hardware_validation='NOT_RUN')
        if self.stress is not None:
            self.summary['tracking_stress'] = dict(status='NOT_RUN',
                provenance='scripted lateral position reference and recorded synthetic lens blackout; not measured aircraft dynamics',
                config=self.stress, blackout_frames=0, blackout_accepted_measurements=0,
                stale_yaw_changes=0, stale_setpoints=0, recovery_s=None)

    def initialize(self, plant):
        if plant.data.time != 0:
            raise ValueError('Initial orientation may only be assigned before physics starts')
        if self.landmark_source == 'native_field':
            from rm27_sim.integration.visual_landmark import admit_native_landmark
            admission = admit_native_landmark(plant, self.scene, self.settings['stand_off_m'])
            self.scene = dict(self.scene, landmark=admission['landmark'],
                              approach_corridor=admission['approach_corridor'])
            self.summary.update(source_kind='native_field', native_landmark_admission=admission)
        # A scene initial condition, never an in-flight pose reset.
        angle = math.radians(self.settings['initial_yaw_degrees'])
        plant.qpos[3:7] = [math.cos(angle/2), 0, 0, math.sin(angle/2)]
        mujoco.mj_forward(plant.model, plant.data)
        self.origin = plant.origin.copy()
        landmark = self.scene['landmark']
        destination = (np.asarray(landmark['center_world_m']) +
                       np.asarray(landmark['front_normal_world']) * self.settings['stand_off_m'])
        self.goal_position = (destination - self.origin) * [1, -1, -1]
        if self.mode == 'standoff' and not self.scene['approach_corridor']['clear']:
            raise ValueError('Approach corridor not verified clear')
        if self.mode == 'standoff':
            self.max_xy_distance_m = max(3., float(np.linalg.norm(self.goal_position[:2]))+.5)
            self.min_height_m = min(-.05, -float(self.goal_position[2])-.25)
        active = plant.model.body('drone_1').id
        self.airframe_colliders = np.flatnonzero((plant.model.geom_bodyid == active) &
            ((plant.model.geom_contype | plant.model.geom_conaffinity) != 0))
        self.summary['active_landmark'] = self.scene['landmark']

    @staticmethod
    def source_timing_valid(telemetry):
        try:
            timings = telemetry.get('source_timing', {})
            return all(timings.get(kind, {}).get('valid') is True for kind in
                       ('LOCAL_POSITION_NED', 'ATTITUDE_QUATERNION', 'ESTIMATOR_STATUS'))
        except (AttributeError, TypeError):
            return False

    @classmethod
    def navigation_valid(cls, telemetry, timestamp):
        try:
            return cls.source_timing_valid(telemetry) and _navigation(telemetry, timestamp)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return False

    def observe(self, rgb, metadata, telemetry):
        if self.navigation_valid(telemetry, metadata['timestamp_ns']/1e9):
            self.observer.submit(rgb, metadata, telemetry)

    def camera_effect(self, rgb, metadata):
        if self.stress is None or self.started is None:
            return
        elapsed = metadata['timestamp_ns']/1e9 - self.started
        begin, end = self.stress['blackout_s']
        if begin <= elapsed < end:
            rgb.fill(0)
            metadata['synthetic_camera_effect'] = dict(kind='full_lens_blackout',
                visual_elapsed_s=elapsed, provenance='declared software test injection')
            self.summary['tracking_stress']['blackout_frames'] += 1

    def stress_position(self, elapsed):
        """Independent test pilot motion; no image or truth input, no pose reset."""
        t = elapsed-self.stress['start_s']
        duration = self.stress['duration_s']
        lateral = (self.stress['lateral_amplitude_m'] * math.sin(2*math.pi*t/self.stress['period_s']) *
                   math.sin(math.pi*t/duration)**2) if 0 < t < duration else 0.
        return np.array([0., lateral, -self.config['hover_height_m']])

    def release_support(self, plant):
        from rm27_sim.integration.visual_scene import remove_support
        if self.scene.get('start_mode') == 'hangar_top':
            if plant.contacts():
                raise ValueError('Hangar-top liftoff must be contact-free')
            self.summary['support_removal'] = dict(required=False, state_mutation=False,
                native_geometry_mutated=False, provenance='hangar and declared top insert remain unchanged')
        else:
            self.summary['support_removal'] = remove_support(plant.model, plant.data)
            self.summary['support_removed'] = True
        self.summary['setup_clear'] = True

    def start(self, timestamp, telemetry):
        if not self.summary['setup_clear']:
            raise RuntimeError('Visual task requires verified setup support clearance')
        self.started = self.last_command_s = timestamp
        matrix = rotation(telemetry['quaternion'])
        self.yaw = math.atan2(matrix[1, 0], matrix[0, 0])
        self.summary['vision_start_s'] = timestamp
        self.resources_started = (time.monotonic(), time.process_time())

    def setpoint(self, timestamp, telemetry):
        result = self.observer.poll()
        if result is not None:
            measurement, reason = admit_measurement(
                result, timestamp, self.settings['max_observation_age_s'], self.camera)
            if measurement is not None:
                if not self.navigation_valid(result.get('telemetry'), measurement.timestamp_ns / 1e9):
                    reason = 'invalid_source_estimator'
                elif self.last_identity is not None and measurement.identity <= self.last_identity:
                    reason = 'nonmonotonic_source_identity'
                else:
                    try:
                        self.goal_yaw = pixel_heading(measurement.pixel, self.camera,
                                                      result['telemetry']['quaternion'])
                    except (ValueError, TypeError):
                        reason = 'invalid_source_bearing'
            accepted = reason is None
            if accepted:
                self.last_measurement = measurement
                self.last_identity = measurement.identity
                self.last_source_s = measurement.timestamp_ns / 1e9
                self.last_result = result
                self.summary['accepted_measurements'] += 1
                if self.stress is not None and result['metadata'].get('synthetic_camera_effect'):
                    self.summary['tracking_stress']['blackout_accepted_measurements'] += 1
            else:
                self.summary['rejected_measurements'] += 1
                reasons = self.summary['rejection_reasons']
                reasons[reason] = reasons.get(reason, 0) + 1
                if reason != 'nonmonotonic_source_identity':
                    self.last_source_s = None
                    self.last_measurement = None
            self.log.write(json.dumps(dict(event='observation', simulation_s=timestamp,
                source_identity=measurement.identity if measurement else None,
                source_timestamp_ns=measurement.timestamp_ns if measurement else None,
                accepted=accepted, rejection_reason=reason,
                pixel=list(measurement.pixel) if accepted else None,
                target_estimate=result['estimate'] if accepted else None,
                host_processing_started_monotonic_ns=result.get('host_processing_started_monotonic_ns')
                    if isinstance(result, dict) else None,
                host_processing_completed_monotonic_ns=result.get('host_processing_completed_monotonic_ns')
                    if isinstance(result, dict) else None), allow_nan=False) + '\n')
        elapsed = max(0., timestamp - self.last_command_s)
        self.last_command_s = timestamp
        current_valid = self.navigation_valid(telemetry, timestamp)
        expires_at_ns = self.last_measurement.expires_at_ns if self.last_measurement else None
        fresh = (self.last_source_s is not None and
                 round(self.last_source_s * 1e9) <= round(timestamp * 1e9) <= expires_at_ns)
        previous_yaw = self.yaw
        if fresh and current_valid and self.mode != 'passive':
            self.yaw = rate_limited_yaw(self.yaw, self.goal_yaw,
                                      math.radians(self.settings['max_yaw_rate_deg_s']), elapsed)
            if self.mode == 'standoff':
                measured_rotation = rotation(telemetry['quaternion'])
                actual_yaw = math.atan2(measured_rotation[1, 0], measured_rotation[0, 0])
                if abs(wrap(self.goal_yaw-actual_yaw)) <= math.radians(self.settings['max_bearing_error_deg']):
                    delta = self.goal_position - self.position
                    distance = np.linalg.norm(delta)
                    if distance > 0:
                        self.position += delta * min(1., self.settings['approach_speed_m_s'] * elapsed / distance)
        if self.stress is not None and current_valid:
            # The independent test motion continues during image loss. Visual
            # yaw updates still obey exactly the original freshness contract.
            self.position = self.stress_position(timestamp-self.started)
            if not fresh:
                stats = self.summary['tracking_stress']
                stats['stale_setpoints'] += 1
                stats['stale_yaw_changes'] += int(self.yaw != previous_yaw)
        self.summary['setpoints'] += 1
        self.log.write(json.dumps(dict(event='setpoint', simulation_s=timestamp,
            position_ned_m=self.position.tolist(), yaw_rad=self.yaw, observation_fresh=fresh,
            source_identity=self.last_identity, command_frame='local_ned',
            yaw_unit='rad', position_unit='m', command_expires_at_simulation_ns=expires_at_ns,
            current_estimator_valid=current_valid,
            hold_reason=('invalid_current_estimator' if not current_valid else
                         'observation_unavailable_or_expired' if not fresh else
                         'passive_mode' if self.mode == 'passive' else None),
            host_pre_send_monotonic_ns=time.monotonic_ns()),
            allow_nan=False) + '\n')
        return self.position.tolist(), self.yaw

    def published(self, timestamp):
        """Separate completion event for local UDP send, not delivery or durability."""
        ended = time.monotonic_ns()
        event = dict(event='setpoint_send_completed', simulation_s=timestamp,
                     source_identity=self.last_identity, host_monotonic_ns=ended)
        if self.last_result is not None:
            event['host_render_complete_to_send_ns'] = ended-self.last_result['metadata']['received_monotonic_ns']
        self.log.write(json.dumps(event, allow_nan=False)+'\n')

    def evaluate(self, timestamp, telemetry, physical, plant):
        if timestamp - self.started > self.settings['max_segment_s']:
            raise TimeoutError('Visual segment did not meet continuous acceptance')
        # This scorer runs after control decisions. Truth never creates a pixel.
        identifier = plant.model.camera(self.camera.name).id
        vector = np.asarray(self.scene['landmark']['center_world_m']) - plant.data.cam_xpos[identifier]
        optical = (plant.data.cam_xmat[identifier].reshape(3, 3) @ np.diag([1., -1., -1.])).T @ vector
        bearing = math.atan2(optical[0], optical[2])
        reference = (self.goal_position if self.mode == 'standoff' else
                     self.stress_position(timestamp-self.started) if self.stress is not None else
                     [0, 0, -self.config['hover_height_m']])
        measured = np.asarray(telemetry['local_position']) - np.asarray(reference)
        scored = np.asarray(physical['position']) - np.asarray(reference)
        gate_config = dict(self.config, hover_height_m=1.)
        def hold(error, velocity, quaternion):
            return _hover_score([error[0], error[1], error[2]-1], velocity, quaternion, 1., gate_config)['passed']
        holds = (hold(measured, telemetry['local_velocity'], telemetry['quaternion']) and
                 hold(scored, physical['velocity'], physical['quaternion']))
        fresh = self.last_source_s is not None and 0 <= timestamp-self.last_source_s <= self.settings['max_observation_age_s']
        if self.mode == 'passive':
            bearing_pass = abs(abs(math.degrees(bearing)) - abs(self.settings['initial_yaw_degrees'])) <= 2
        else:
            bearing_pass = abs(math.degrees(bearing)) <= self.settings['max_bearing_error_deg']
        passed = bool(holds and fresh and bearing_pass)
        if self.stress is not None:
            relative = timestamp-self.started
            begin, end = self.stress['blackout_s']
            stats = self.summary['tracking_stress']
            if end <= relative and stats['recovery_s'] is None:
                recovered = fresh and abs(math.degrees(bearing)) <= self.settings['max_bearing_error_deg']
                self.recovery_since = (timestamp if self.recovery_since is None else self.recovery_since) if recovered else None
                if self.recovery_since is not None and timestamp-self.recovery_since >= .5:
                    stats['recovery_s'] = self.recovery_since-self.started-end
            # Cannot finish before the complete challenge has actually run.
            passed = passed and relative >= self.stress['start_s']+self.stress['duration_s']
        self.stable_since = timestamp if passed and self.stable_since is None else self.stable_since if passed else None
        self.summary.update(last_bearing_error_deg=math.degrees(bearing),
                            last_position_error_m=scored.tolist(), last_speed_m_s=float(np.linalg.norm(physical['velocity'])))
        if self.mode == 'standoff':
            position_world = np.asarray(physical['position']) * [1, -1, -1] + self.origin
            stand_off = float((position_world - self.scene['landmark']['center_world_m']) @
                             np.asarray(self.scene['landmark']['front_normal_world']))
            self.summary.update(last_stand_off_m=stand_off,
                                camera_to_light_m=float(np.linalg.norm(vector)),
                                camera_normal_stand_off_m=float(-vector @
                                    np.asarray(self.scene['landmark']['front_normal_world'])))
            # Conservative collision-AABB support along the declared lens plane
            # normal; this is a projected clearance, not minimum mesh distance.
            ids = self.airframe_colliders
            matrices = plant.data.geom_xmat[ids].reshape(-1, 3, 3)
            normal = np.asarray(self.scene['landmark']['front_normal_world'])
            centers = plant.data.geom_xpos[ids] + np.einsum('nij,nj->ni', matrices, plant.model.geom_aabb[ids, :3])
            radii = np.einsum('ni,ni->n', np.abs(np.einsum('nji,j->ni', matrices, normal)),
                              plant.model.geom_aabb[ids, 3:])
            self.summary['airframe_normal_plane_clearance_m'] = float(
                np.min((centers-self.scene['landmark']['center_world_m']) @ normal-radii))
            passed = passed and abs(stand_off-self.settings['stand_off_m']) <= .1
            if not passed:
                self.stable_since = None
        if timestamp-self.last_log_s >= .1:
            if self.stress is not None:
                if len(self.stress_scores) >= math.ceil(self.settings['max_segment_s']*10)+2:
                    raise RuntimeError('Bounded tracking stress score capacity exceeded')
                yaw = math.atan2(rotation(physical['quaternion'])[1, 0], rotation(physical['quaternion'])[0, 0])
                self.stress_scores.append((timestamp-self.started, math.degrees(bearing),
                    physical['position'][1], math.degrees(yaw), fresh))
            rss = None
            try:
                rss = int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/(1024**2)
            except (OSError, IndexError, ValueError):
                pass
            resources = self.summary.setdefault('parent_resources', {'samples': 0})
            resources['samples'] += 1
            if rss is not None:
                resources.setdefault('first_rss_mib', rss)
                resources['last_rss_mib'] = rss
                resources['min_rss_mib'] = min(resources.get('min_rss_mib', rss), rss)
                resources['max_rss_mib'] = max(resources.get('max_rss_mib', rss), rss)
            wall = time.monotonic()-self.resources_started[0]
            resources['cpu_utilization_percent'] = 100*(time.process_time()-self.resources_started[1])/wall if wall else 0.
            self.log.write(json.dumps(dict(event='independent_score', simulation_s=timestamp,
                bearing_error_deg=math.degrees(bearing), position_error_m=scored.tolist(),
                passed=passed, position_reference_ned_m=list(reference), parent_rss_mib=rss), allow_nan=False) + '\n')
            self.last_log_s = timestamp
        if self.stable_since is not None and timestamp-self.stable_since >= self.config['hover_duration_s']:
            if self.stress is not None:
                self.finish_stress()
            self.summary.update(passed=True, continuous_duration_s=timestamp-self.stable_since,
                                segment_duration_s=timestamp-self.started)
            return True
        return False

    def finish_stress(self):
        scores = np.asarray(self.stress_scores, float)
        start, stop = self.stress['start_s'], self.stress['start_s']+self.stress['duration_s']
        begin, end = self.stress['blackout_s']
        motion = scores[(scores[:, 0] >= start) & (scores[:, 0] < stop)]
        visible = motion[(motion[:, 0] < begin) | (motion[:, 0] >= end)]
        stats = self.summary['tracking_stress']
        stats.update(dynamic_samples=len(visible),
            lateral_span_m=float(np.ptp(motion[:, 2])),
            yaw_span_deg=float(np.ptp(np.degrees(np.unwrap(np.radians(motion[:, 3]))))),
            bearing_rms_deg=float(np.sqrt(np.mean(visible[:, 1]**2))),
            bearing_p95_abs_deg=float(np.percentile(np.abs(visible[:, 1]), 95)),
            bearing_peak_abs_deg=float(np.max(np.abs(visible[:, 1]))))
        checks = dict(motion_exercised=stats['lateral_span_m'] >= self.stress['min_lateral_span_m'],
            blackout_exercised=stats['blackout_frames'] >= 8,
            no_blackout_measurements=stats['blackout_accepted_measurements'] == 0,
            stale_command_hold=stats['stale_setpoints'] >= 1 and stats['stale_yaw_changes'] == 0,
            recovery=stats['recovery_s'] is not None and stats['recovery_s'] <= self.stress['max_recovery_s'])
        if self.mode != 'passive':
            checks.update(dynamic_bearing=stats['bearing_peak_abs_deg'] <= self.stress['max_dynamic_bearing_error_deg'],
                          heading_exercised=stats['yaw_span_deg'] >= self.stress['min_yaw_span_deg'])
        else:
            checks['passive_error_exercised'] = stats['bearing_peak_abs_deg'] >= 2.5
        stats.update(status='PASS' if all(checks.values()) else 'FAIL', checks=checks,
                     visual_correction_enabled=self.mode != 'passive')
        if not all(checks.values()):
            raise RuntimeError(f'Tracking stress gates failed: {checks}')

    def acceptance_result(self):
        return dict(continuous_duration_s=self.summary['continuous_duration_s'],
                    bearing_error_deg=self.summary['last_bearing_error_deg'], mode=self.mode)


def load_config(path):
    values = json.loads(Path(path).read_text())
    required = {'scene', 'camera', 'px4_parameters', 'hover_duration_s', 'max_simulation_s', 'max_wall_s',
                'max_horizontal_error_m', 'max_vertical_error_m', 'max_hover_speed_m_s', 'max_tilt_deg', 'visual'}
    if not isinstance(values, dict) or set(values) != required:
        raise ValueError(f'Visual configuration requires {sorted(required)}')
    parameters = values['px4_parameters']
    yaw_parameters = {'MC_YAW_P', 'MC_YAW_TQ_CUTOFF'}
    if (not isinstance(parameters, dict) or not yaw_parameters <= set(parameters) or
            set(parameters) - yaw_parameters - {'EKF2_RNG_CTRL'}):
        raise ValueError('px4_parameters requires the reviewed simulation yaw angle gain and torque cutoff')
    if 'EKF2_RNG_CTRL' in parameters and (isinstance(parameters['EKF2_RNG_CTRL'], bool) or
            parameters['EKF2_RNG_CTRL'] != 0 or
            not isinstance(values.get('visual'), dict) or
            values['visual'].get('landmark_source') != 'native_field'):
        raise ValueError('Only the native-map experiment admits EKF2_RNG_CTRL=0 for EV-only height fusion')
    for name, upper in (('MC_YAW_P', 3.), ('MC_YAW_TQ_CUTOFF', 10.)):
        value = parameters[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= upper:
            raise ValueError(f'px4_parameters.{name} must be finite in (0, {upper}]')
    scene = values['scene']
    scene_required = {'subset', 'expected_scene_sha256', 'lift_height_m', 'beacon'}
    if not isinstance(scene, dict) or not scene_required <= set(scene) or set(scene)-scene_required-{'start_mode'}:
        raise ValueError('scene requires subset, expected_scene_sha256, lift_height_m and beacon; optional start_mode')
    start_mode = scene.get('start_mode', 'temporary_platform')
    if start_mode not in ('temporary_platform', 'hangar_top'):
        raise ValueError('scene.start_mode must be temporary_platform or hangar_top')
    if (not isinstance(scene['subset'], str) or not scene['subset'] or
            not isinstance(scene['expected_scene_sha256'], str) or
            len(scene['expected_scene_sha256']) != 64 or
            any(c not in '0123456789abcdef' for c in scene['expected_scene_sha256'])):
        raise ValueError('scene subset path and SHA-256 are required')
    lift = scene['lift_height_m']
    max_lift = 3. if start_mode == 'hangar_top' else 1.
    if isinstance(lift, bool) or not isinstance(lift, (int, float)) or not math.isfinite(lift) or not .1 <= lift <= max_lift:
        raise ValueError(f'scene lift_height_m must be in [.1, {max_lift:g}]')
    beacon = scene['beacon']
    if not isinstance(beacon, dict) or set(beacon) != {'center_world_m', 'front_normal_world', 'radius_m'}:
        raise ValueError('scene beacon requires center_world_m, front_normal_world and radius_m')
    center, normal = (np.asarray(beacon[k], float) for k in ('center_world_m', 'front_normal_world'))
    radius = beacon['radius_m']
    if (center.shape != (3,) or normal.shape != (3,) or not np.isfinite(np.r_[center, normal]).all() or
            not np.isclose(np.linalg.norm(normal), 1) or isinstance(radius, bool) or
            not isinstance(radius, (int, float)) or not math.isfinite(radius) or not .005 <= radius <= .2):
        raise ValueError('scene beacon requires finite position, unit normal and radius [.005, .2]')
    camera = CameraConfig(**values['camera'])
    expected = {'mode', 'initial_yaw_degrees', 'max_observation_age_s', 'max_yaw_rate_deg_s',
                'max_bearing_error_deg', 'max_segment_s', 'stand_off_m', 'approach_speed_m_s'}
    if (not isinstance(values['visual'], dict) or not expected <= set(values['visual']) or
            set(values['visual']) - expected - {'landmark_source', 'stress'}):
        raise ValueError(f'visual requires {sorted(expected)}')
    visual = values['visual']
    if visual.get('landmark_source', 'simulation_fixture') not in ('simulation_fixture', 'native_field'):
        raise ValueError('visual.landmark_source must be simulation_fixture or native_field')
    if visual['mode'] not in ('heading', 'passive', 'standoff'):
        raise ValueError('visual.mode must be heading, passive or standoff')
    bounds = {'initial_yaw_degrees': (-30, 30), 'max_observation_age_s': (.01, .5),
              'max_yaw_rate_deg_s': (1, 45), 'max_bearing_error_deg': (.1, 2),
              'max_segment_s': (5, 90), 'stand_off_m': (1, 2), 'approach_speed_m_s': (.01, .3)}
    for key, (lo, hi) in bounds.items():
        value = visual[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'visual.{key} must be finite in [{lo}, {hi}]')
    if 'stress' in visual:
        stress = visual['stress']
        limits = {'start_s': (3, 10), 'duration_s': (8, 30),
                  'lateral_amplitude_m': (.1, .2), 'period_s': (4, 10),
                  'min_lateral_span_m': (.2, .4), 'min_yaw_span_deg': (1, 5),
                  'max_dynamic_bearing_error_deg': (2, 8), 'max_recovery_s': (1, 5)}
        if visual['mode'] == 'standoff' or not isinstance(stress, dict) or set(stress) != set(limits) | {'blackout_s'}:
            raise ValueError('visual.stress requires a bounded heading/passive test profile')
        for key, (lo, hi) in limits.items():
            value = stress[key]
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f'visual.stress.{key} must be finite in [{lo}, {hi}]')
        blackout = stress['blackout_s']
        end = stress['start_s']+stress['duration_s']
        if (not isinstance(blackout, list) or len(blackout) != 2 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in blackout) or
                not stress['start_s'] < blackout[0] < blackout[1] < end or
                not .8 <= blackout[1]-blackout[0] <= 1.5 or
                end+values['hover_duration_s'] >= visual['max_segment_s']):
            raise ValueError('visual.stress requires an internal .8–1.5 s blackout and time for the original final hold')
    if (camera.width, camera.height, camera.fps) != (640, 480, 10):
        raise ValueError('The validated host detector profile requires 640x480 at 10 Hz')
    if camera.max_frames * camera.width * camera.height * 3 > camera.max_payload_bytes:
        raise ValueError('Declared camera payload cannot cover frame budget')
    if values['max_wall_s'] > 600:
        raise ValueError('Wall deadline must be bounded to 600 s')
    # Normal shared admission validates positive/finite hold and budget fields.
    from .px4_hover import _configuration
    _configuration(dict(values, hover_height_m=1.))
    return values


def run(config_path, output_path, firmware_source, detector, detector_config, *, scene_directory=None, instance=76):
    from rm27_px4_sitl.build import verify
    from rm27_tracking.pipeline import ProcessingConfig
    from rm27_tracking.replay import run as replay
    from rm27_sim.integration.visual_scene import prepare_scene, _verify_source
    from rm27_sim.replay.vision_observer import RGBObserver
    from rm27_sim.replay.vision_validation import verify as verify_detector_replay

    config_path, output = Path(config_path).resolve(), Path(output_path).resolve()
    values = load_config(config_path)
    if type(instance) is not int or not 0 <= instance <= 99:
        raise ValueError('instance must be an integer in [0, 99]')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    detector, detector_config = Path(detector).resolve(), Path(detector_config).resolve()
    if not detector.is_file() or not detector_config.is_file():
        raise FileNotFoundError('Build dart_rgb_stream and provide its simulation_green.conf; see README')
    firmware_source = verify(firmware_source)
    scene_values = values['scene']
    source = (ROOT / scene_values['subset']).resolve()
    source_summary, _, _ = _verify_source(source, scene_values['expected_scene_sha256'])
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(passed=False, status='IN_PROGRESS', scope='non-contact simulated-camera PX4 experiment',
                   config=values, source_kind=values['visual'].get('landmark_source', 'simulation_fixture'),
                   native_base_visual_control='NOT_RUN',
                   hardware_validation='NOT_RUN', config_sha256=_sha256(config_path),
                   detector_sha256=_sha256(detector), detector_config_sha256=_sha256(detector_config),
                   sim_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                   versions={'mujoco': mujoco.__version__, **{p: importlib.metadata.version(p) for p in
                             ('rm27-tracking', 'rm27-px4-sitl', 'numpy')}},
                   code_sha256={name: _sha256(ROOT/name) for name in (
                       'rm27_sim/autopilot/visual_heading.py', 'rm27_sim/autopilot/px4_hover.py',
                       'rm27_sim/replay/onboard_camera.py', 'rm27_sim/replay/vision_observer.py',
                       'rm27_sim/replay/vision_validation.py', 'rm27_sim/integration/visual_scene.py',
                       'rm27_sim/integration/visual_landmark.py')})
    started, cpu_start = time.monotonic(), time.process_time()
    children_start = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        if scene_directory is None:
            scene = prepare_scene(source, output/'scene', expected_scene_sha256=scene_values['expected_scene_sha256'],
                                  camera_config=values['camera'], lift_height_m=scene_values['lift_height_m'],
                                  start_mode=scene_values.get('start_mode', 'temporary_platform'),
                                  initial_yaw_degrees=values['visual']['initial_yaw_degrees'],
                                  fixture_position_world_m=scene_values['beacon']['center_world_m'],
                                  fixture_front_normal_world=scene_values['beacon']['front_normal_world'],
                                  fixture_radius_m=scene_values['beacon']['radius_m'])
        else:
            scene = json.loads((Path(scene_directory)/'summary.json').read_text())
            requested_camera = CameraConfig(**values['camera'])
            cached_camera = CameraConfig(**scene['camera'])
            optical = ('width', 'height', 'name', 'vertical_fov_degrees', 'position_body_m', 'xyaxes')
            if (not scene.get('passed') or scene['mujoco_version'] != mujoco.__version__ or
                    _sha256(scene['compiled_model']) != scene['compiled_model_sha256'] or
                    _sha256(scene['scene']) != scene['scene_sha256'] or
                    scene['source_scene_sha256'] != scene_values['expected_scene_sha256'] or
                    scene.get('start_mode', 'temporary_platform') != scene_values.get('start_mode', 'temporary_platform') or
                    (scene.get('start_mode') == 'hangar_top' and
                     not math.isclose(scene['initial_yaw_degrees'], values['visual']['initial_yaw_degrees'])) or
                    not np.allclose(scene['landmark']['center_world_m'], scene_values['beacon']['center_world_m']) or
                    not np.allclose(scene['landmark']['front_normal_world'], scene_values['beacon']['front_normal_world']) or
                    not math.isclose(scene['landmark']['radius_m'], scene_values['beacon']['radius_m']) or
                    not math.isclose(scene['hold_world_m'][2]-scene['initial_world_m'][2], scene_values['lift_height_m']) or
                    any(not np.allclose(getattr(requested_camera, k), getattr(cached_camera, k))
                        if k != 'name' else getattr(requested_camera, k) != getattr(cached_camera, k) for k in optical)):
                raise ValueError('Cached visual scene does not match verified source/version/configuration')
        values['hover_height_m'] = float(scene['hold_world_m'][2] -
                                       source_summary['aircraft']['slots_world_m']['slot_1'][2])
        summary['scene'] = scene
        with ExitStack() as resources:
            log = resources.enter_context((output/'observations.jsonl').open('x'))
            observer = resources.enter_context(RGBObserver(detector, detector_config, output/'vision', timeout_s=.5,
                                               max_completed_records=CameraConfig(**values['camera']).max_frames))
            experiment = VisualHeading(values, scene, observer, log)
            flight = run_hover(scene['compiled_model'], output/'flight', firmware_source, values,
                               instance=instance, experiment=experiment)
            summary.update(flight=flight, observer=observer.stats)
            if not flight['passed']:
                raise RuntimeError(f"Visual SITL failed: {flight.get('failure', flight['phase'])}")
        summary['observer'] = observer.stats
        recording = output/'flight/camera/recording/manifest.json'
        processing = ProcessingConfig(fps=10, width=320, height=240, grayscale=True)
        first = replay(recording, output/'replay-1', processing)
        second = replay(recording, output/'replay-2', processing)
        summary['replays'] = [first, second]
        if (not first['passed'] or not second['passed'] or
                first['frame_count'] != flight['camera']['recorded_frames'] or
                first['frame_count'] != second['frame_count'] or
                first['processed_frames_sha256'] != second['processed_frames_sha256']):
            raise RuntimeError('Exact shared replay count/pixel digest mismatch')
        summary['detector_replay'] = verify_detector_replay(recording, output/'vision/results.jsonl',
                                                           detector, detector_config, output/'detector-replay')
        _verify_source(source, scene_values['expected_scene_sha256'])
        if any(_sha256(ROOT/name) != digest for name, digest in summary['code_sha256'].items()):
            raise ValueError('Experiment source changed during run')
        summary.update(passed=True, status='PASS', original_inputs_unchanged=True)
        if values['visual'].get('landmark_source') == 'native_field':
            summary['native_base_visual_control'] = 'PASS'
    except BaseException as exc:
        summary.update(status='FAIL', failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if 'observer' in locals():
            summary['observer'] = observer.stats
            summary['observer']['shutdown_uncompleted_frames'] = (observer.stats['submitted'] -
                observer.stats['completed'] - observer.stats['replaced_frames'])
        elapsed = time.monotonic()-started
        summary.update(elapsed_wall_s=elapsed, parent_cpu_s=time.process_time()-cpu_start,
                       parent_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                       child_cpu_s=(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+
                                    resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime-
                                    children_start.ru_utime-children_start.ru_stime))
        (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return summary
