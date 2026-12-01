"""Read-only PX4 identification and held-out, recorded-input MuJoCo replay."""

import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import importlib.util
import json
from pathlib import Path
import re
import struct
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from pyulog import ULog
from scipy.optimize import lsq_linear, minimize_scalar
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation, Slerp


FLU_FROM_FRD = np.diag([1., -1., -1.])
ENU_FROM_NED = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
TOPICS = ('actuator_motors', 'esc_status', 'battery_status', 'vehicle_angular_velocity',
          'vehicle_acceleration', 'vehicle_attitude', 'vehicle_land_detected')
CHANNELS = ('body_specific_z_m_s2', 'world_up_m_s2', 'roll_rad_s', 'pitch_rad_s', 'yaw_rad_s')
RPM_SCALE = 25000.
VOLTAGE_REFERENCE = 7.6
SAMPLE_S = 0.005
WARMUP_S = 0.3
MAX_GAP_S = 0.025


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(topic, name, size=3):
    return np.column_stack([topic[f'{name}[{index}]'] for index in range(size)])


def metrics(actual, predicted):
    error = np.asarray(predicted) - actual
    variance = np.var(actual)
    return dict(rmse=float(np.sqrt(np.mean(error**2))), bias=float(np.mean(error)),
                mae=float(np.mean(np.abs(error))), r2=float(1 - np.mean(error**2) / variance) if variance > 0 else None)


def checked_times(topic, field, origin):
    ticks = np.asarray(topic[field], dtype=np.int64)
    require(len(ticks) > 1 and np.min(ticks) > 0 and np.all(np.diff(ticks) > 0),
            f'{field}: timestamps must be positive and strictly increasing')
    return (ticks - origin) * 1e-6


def check_coverage(times, first, last):
    require(times[0] <= first < last <= times[-1], f'Missing time coverage [{first}, {last}]')
    lower = np.searchsorted(times, first, side='right') - 1
    upper = np.searchsorted(times, last, side='left')
    gap = float(np.diff(times[lower:upper + 1]).max())
    require(gap <= MAX_GAP_S, f'Data gap {gap:.6f}s exceeds {MAX_GAP_S}s')
    return gap


def lag(values, tau_s, step_s, initial_zero=True):
    pole = np.exp(-step_s / tau_s)
    values = np.asarray(values)
    initial = np.zeros_like(values[:1]) if initial_zero else values[:1]
    return lfilter([0., 1 - pole], [1., -pole], values, axis=0, zi=initial)[0]


def validate_manifest(config):
    require(config.get('schema_version') == 1, 'Expected schema_version 1')
    require(np.isfinite(config['mass_kg']) and config['mass_kg'] > 0, 'Invalid mass_kg')
    require(bool(config['logs']), 'At least one log is required')
    found = set()
    fit_count, validation_count, thrust_count = 0, 0, 0
    for record in config['logs']:
        require(re.fullmatch(r'[A-Za-z0-9_-]+', record['id']) is not None, 'Invalid log id')
        require(record['id'] not in found, 'Duplicate log id')
        found.add(record['id'])
        require(re.fullmatch(r'[0-9a-f]{64}', record['sha256']) is not None, 'Pin each original ULog SHA-256')
        spans = []
        for role in ('fit', 'validation'):
            for span in record[role]:
                require(len(span) == 2 and np.isfinite(span).all() and WARMUP_S <= span[0] < span[1], 'Invalid time span')
                require(span[1] - span[0] >= .5, 'Each span must be at least 0.5s')
                require(np.isclose((span[1] - span[0]) / SAMPLE_S, round((span[1] - span[0]) / SAMPLE_S)), 'Span must align to 5 ms samples')
                spans.append((span[0], span[1]))
                fit_count += role == 'fit'
                validation_count += role == 'validation'
                thrust_count += role == 'fit' and record.get('fit_thrust', False)
        spans.sort()
        require(all(previous[1] < current[0] for previous, current in zip(spans, spans[1:])), 'Fit and validation spans must not overlap or share endpoints')
    require(fit_count and thrust_count and validation_count, 'Need thrust fitting, RPM fitting and validation spans')
    require(bool(config.get('protected_sha256')), 'Pin protected model files')


class FlightLog:
    def __init__(self, path):
        self.path = Path(path)
        self.log = ULog(str(path), list(TOPICS))
        motor = self.topic('actuator_motors')
        self.origin = int(motor['timestamp'][0])

    def topic(self, name):
        try:
            return self.log.get_dataset(name).data
        except (KeyError, IndexError) as error:
            raise ValueError(f'{self.path.name}: missing topic {name}') from error

    def times(self, name, field='timestamp_sample'):
        return checked_times(self.topic(name), field, self.origin)

    def inspect(self):
        topics = {}
        for name in TOPICS:
            topic = self.topic(name)
            field = 'timestamp_sample' if name in ('vehicle_acceleration', 'vehicle_angular_velocity', 'vehicle_attitude') else 'timestamp'
            times = self.times(name, field)
            topics[name] = dict(samples=len(times), start_s=float(times[0]), end_s=float(times[-1]),
                                maximum_gap_s=float(np.diff(times).max()))
        land = self.topic('vehicle_land_detected')
        time = self.times('vehicle_land_detected', 'timestamp')
        airborne = np.flatnonzero(~land['ground_contact'].astype(bool))
        runs = np.split(airborne, np.flatnonzero(np.diff(airborne) != 1) + 1)
        info = {key: self.log.msg_info_dict.get(key) for key in ('ver_sw', 'ver_hw', 'sys_name')}
        parameters = {key: value for key, value in self.log.initial_parameters.items()
                      if key.startswith(('CA_ROTOR', 'PWM_MAIN_FUNC', 'DSHOT'))}
        return dict(path=str(self.path.resolve()), sha256=digest(self.path), firmware=info, topics=topics,
                    airborne_intervals_s=[[float(time[run[0]]), float(time[run[-1]])] for run in runs if len(run)],
                    parameters=parameters, parameter_changes=[list(change) for change in self.log.changed_parameters])

    def sample(self, start, stop, step_s):
        count = round((stop - start) / step_s)
        require(np.isclose(count * step_s, stop - start), 'Sample step must divide interval')
        times = start + np.arange(count + 1) * step_s
        motor_time = self.times('actuator_motors', 'timestamp')
        gaps = {'motor': check_coverage(motor_time, start, stop)}
        indices = np.searchsorted(motor_time, times + 1e-11, side='right') - 1
        commands = vector(self.topic('actuator_motors'), 'control', 4)[indices]
        require(np.isfinite(commands).all() and np.min(commands) >= 0 and np.max(commands) <= 1, 'Invalid motor commands')
        motor = self.topic('actuator_motors')
        if 'reversible_flags' in motor:
            require(not np.any(motor['reversible_flags'][indices] & 15), 'Reversible motors are unsupported')
        battery_time = self.times('battery_status', 'timestamp')
        require(battery_time[0] <= start and battery_time[-1] >= stop, 'Battery time coverage missing')
        battery_indices = np.searchsorted(battery_time, times + 1e-11, side='right') - 1
        require(np.max(times - battery_time[battery_indices]) < .5, 'Stale battery telemetry')
        voltage = self.topic('battery_status')['voltage_v'][battery_indices]
        require(np.isfinite(voltage).all() and np.min(voltage) > 0, 'Invalid voltage')
        land_time = self.times('vehicle_land_detected', 'timestamp')
        require(land_time[0] <= start and land_time[-1] >= stop, 'Land detector time coverage missing')
        land_indices = np.searchsorted(land_time, times + 1e-11, side='right') - 1
        require(not np.any(self.topic('vehicle_land_detected')['ground_contact'][land_indices]), 'Interval includes ground contact')

        def sensor(name):
            stamps = self.times(name)
            gaps[name] = check_coverage(stamps, start, stop)
            values = vector(self.topic(name), 'xyz') @ FLU_FROM_FRD
            return np.column_stack([np.interp(times, stamps, column) for column in values.T])

        rates = sensor('vehicle_angular_velocity')
        specific = sensor('vehicle_acceleration')
        attitude_time = self.times('vehicle_attitude')
        gaps['attitude'] = check_coverage(attitude_time, start, stop)
        if 'quat_reset_counter' in self.topic('vehicle_attitude'):
            resets = self.topic('vehicle_attitude')['quat_reset_counter'][(attitude_time >= start) & (attitude_time <= stop)]
            require(np.all(resets == resets[0]), 'Attitude reset within interval')
        quaternions = vector(self.topic('vehicle_attitude'), 'q', 4)
        require(np.allclose(np.linalg.norm(quaternions, axis=1), 1., atol=.01), 'Invalid attitude quaternions')
        rotations = ENU_FROM_NED @ Slerp(attitude_time, Rotation.from_quat(quaternions, scalar_first=True))(times).as_matrix() @ FLU_FROM_FRD
        rpm = []
        esc = self.topic('esc_status')
        for function in range(101, 105):
            candidates = [index for index in range(8) if f'esc[{index}].actuator_function' in esc
                          and np.any(esc[f'esc[{index}].actuator_function'] == function)]
            require(len(candidates) == 1, f'ESC actuator_function {function} mapping ambiguous or absent')
            index = candidates[0]
            prefix = f'esc[{index}].'
            ticks = (esc[prefix + 'timestamp'].astype(np.int64) - self.origin) * 1e-6
            selection = (ticks >= start - MAX_GAP_S) & (ticks <= stop + MAX_GAP_S)
            valid = ((esc[prefix + 'actuator_function'] == function) & (esc[prefix + 'esc_rpm'] > 0)
                     & ((esc['esc_online_flags'] & (1 << index)) != 0))
            if prefix + 'failures' in esc:
                valid &= esc[prefix + 'failures'] == 0
            require(np.all(valid[selection]), f'ESC {function}: offline/invalid telemetry')
            ticks, first = np.unique(ticks[valid], return_index=True)
            gaps[f'esc_{function}'] = check_coverage(ticks, start, stop)
            rpm.append(np.interp(times, ticks, esc[prefix + 'esc_rpm'][valid][first]))
        observed = np.column_stack([specific[:, 2], np.einsum('ij,ij->i', rotations[:, 2], specific) - 9.81, rates])
        require(np.isfinite(observed).all() and np.isfinite(rpm).all(), 'Nonfinite observations')
        return dict(time=times, command=commands, voltage=voltage, rpm=np.array(rpm).T,
                    rotation=rotations, observed=observed, max_gap_s=gaps)


def continuous_intervals(streams, first, last):
    """Intersect logged coverage without interpolating across a >25 ms gap."""
    first = max(first, *(float(times[0]) for times in streams))
    last = min(last, *(float(times[-1]) for times in streams))
    previous, spans = first, []
    gaps = sorted((float(times[index]), float(times[index + 1])) for times in streams
                  for index in np.flatnonzero(np.diff(times) > MAX_GAP_S))
    for start, stop in gaps:
        if stop <= previous or start >= last:
            continue
        if start > previous:
            spans.append([previous, start])
        previous = max(previous, stop)
    if previous < last:
        spans.append([previous, last])
    return spans


def gap_summary(times):
    gaps = np.diff(times)
    missing = np.flatnonzero(gaps > MAX_GAP_S)
    largest = sorted(missing, key=lambda index: gaps[index], reverse=True)[:10]
    return dict(samples=len(times), first_s=float(times[0]), last_s=float(times[-1]),
        mean_logged_hz=float((len(times) - 1) / (times[-1] - times[0])),
        max_gap_s=float(max(gaps)), gaps_over_25ms=len(missing),
        largest_gaps_s=[[float(times[index]), float(times[index + 1])] for index in largest])


def quality_data(flight):
    """Inventory and apply the existing sample gate; no fitting or simulation.

    Accepted windows are 0.5 s analysis tiles with the existing 0.3 s warmup.
    Tiling is deliberately conservative, not an exhaustive search for all usable
    data. No fit/held-out allocation or excitation qualification is inferred.
    """
    required = {
        'actuator_motors': ('timestamp', *(f'control[{i}]' for i in range(4))),
        'vehicle_angular_velocity': ('timestamp_sample', *(f'xyz[{i}]' for i in range(3))),
        'vehicle_acceleration': ('timestamp_sample', *(f'xyz[{i}]' for i in range(3))),
        'vehicle_attitude': ('timestamp_sample', *(f'q[{i}]' for i in range(4))),
        'battery_status': ('timestamp', 'voltage_v'),
        'vehicle_land_detected': ('timestamp', 'ground_contact'),
        'esc_status': ('esc_online_flags',),
    }
    result = dict(status='BLOCKED', missing_topics=[], missing_fields={}, invalid_data=[],
                  streams={}, joint_continuous_count=0, longest_joint_continuous_s=0.,
                  longest_joint_intervals_s=[], usable_intervals_s=[], rejected_intervals=[])
    topics, times_by_topic, high_rate = {}, {}, []
    for name, fields in required.items():
        try:
            topic = flight.topic(name)
        except (ValueError, KeyError, IndexError):
            result['missing_topics'].append(name)
            continue
        topics[name] = topic
        missing = [field for field in fields if field not in topic]
        if missing:
            result['missing_fields'][name] = missing
        clock = fields[0]
        if name == 'esc_status' or clock not in topic:
            continue
        try:
            times = checked_times(topic, clock, flight.origin)
            for field in fields:
                if field in topic:
                    require(np.asarray(topic[field]).shape == times.shape, f'{name}.{field}: wrong sample shape')
        except (ValueError, TypeError) as error:
            result['invalid_data'].append(f'{name}: {error}')
            continue
        times_by_topic[name] = times
        result['streams'][name] = dict(gap_summary(times), timestamp_field=clock,
            gap_limit_s=MAX_GAP_S if name not in ('battery_status', 'vehicle_land_detected') else None)
        if name not in ('battery_status', 'vehicle_land_detected'):
            high_rate.append(times)
    if 'esc_status' in topics:
        esc = topics['esc_status']
        for function in range(101, 105):
            slots = [i for i in range(8) if f'esc[{i}].actuator_function' in esc
                     and np.any(esc[f'esc[{i}].actuator_function'] == function)]
            if len(slots) != 1:
                result['invalid_data'].append(f'ESC actuator_function {function} mapping ambiguous or absent')
                continue
            prefix = f'esc[{slots[0]}].'
            missing = [prefix + field for field in ('timestamp', 'esc_rpm') if prefix + field not in esc]
            if missing:
                result['missing_fields'][f'esc_{function}'] = missing
                continue
            ticks = np.asarray(esc[prefix + 'timestamp'], dtype=np.int64)
            # Repeated per-ESC stamps in outer messages are normal: sample()
            # deduplicates them too. Invalid/online/RPM checks remain in sample().
            times = np.unique((ticks[ticks > 0] - flight.origin) * 1e-6)
            if len(times) < 2:
                result['invalid_data'].append(f'ESC {function}: insufficient timestamp coverage')
                continue
            if any(np.asarray(esc[field]).shape != ticks.shape for field in
                   (prefix + 'actuator_function', prefix + 'esc_rpm', 'esc_online_flags') if field in esc):
                result['invalid_data'].append(f'ESC {function}: wrong sample shape')
                continue
            high_rate.append(times)
            result['streams'][f'esc_{function}'] = dict(gap_summary(times),
                timestamp_field=prefix + 'timestamp', gap_limit_s=MAX_GAP_S)
    if result['missing_topics'] or result['missing_fields'] or result['invalid_data']:
        return result
    first = max(0., *(float(times[0]) for times in times_by_topic.values()))
    last = min(float(times[-1]) for times in times_by_topic.values())
    spans = continuous_intervals(high_rate, first, last)
    result['joint_continuous_count'] = len(spans)
    ranked = sorted(spans, key=lambda span: span[1] - span[0], reverse=True)
    result['longest_joint_intervals_s'] = ranked[:10]
    result['longest_joint_continuous_s'] = ranked[0][1] - ranked[0][0] if ranked else 0.
    # Split at land transitions so a valid airborne interior is not rejected
    # merely because the recording also contains takeoff/landing on the ground.
    land_time = times_by_topic['vehicle_land_detected']
    airborne = np.flatnonzero(~topics['vehicle_land_detected']['ground_contact'].astype(bool))
    runs = np.split(airborne, np.flatnonzero(np.diff(airborne) != 1) + 1)
    for run in runs:
        if not len(run):
            continue
        for start, stop in spans:
            start, stop = max(start, float(land_time[run[0]])), min(stop, float(land_time[run[-1]]))
            analysis = np.ceil((start + WARMUP_S) / SAMPLE_S) * SAMPLE_S
            while analysis + .5 <= stop:
                end = analysis + .5
                try:
                    flight.sample(float(analysis - WARMUP_S), float(end), SAMPLE_S)
                except (ValueError, KeyError, IndexError, TypeError) as error:
                    result['rejected_intervals'].append(dict(interval_s=[float(analysis), float(end)], reason=str(error)))
                else:
                    result['usable_intervals_s'].append([float(analysis), float(end)])
                analysis = end
    if result['usable_intervals_s']:
        result['status'] = 'PASS'
    else:
        result['reason'] = 'No inspected 0.5 s analysis window plus 0.3 s warmup passed FlightLog.sample'
    return result


def record_boundary_complete(path):
    """Detect a cut packet which pyulog may silently accept; not a second parser."""
    with Path(path).open('rb') as source:
        if len(source.read(16)) != 16:
            return False
        remaining = Path(path).stat().st_size - 16
        while remaining:
            if remaining < 3:
                return False
            size = int.from_bytes(source.read(2), 'little')
            source.read(1)
            remaining -= 3
            if size > remaining:
                return False
            source.seek(size, 1)
            remaining -= size
    return True


def quality_logs(paths):
    """Report unique source content once, including unusable and unreadable logs."""
    result = dict(schema_version=1, profile=dict(id='px4-native-identification-25ms-v1',
        maximum_high_rate_gap_s=MAX_GAP_S, warmup_s=WARMUP_S, analysis_window_s=.5,
        sample_step_s=SAMPLE_S, scope='Data gate only; no excitation, identifiability, fitting or flight qualification',
        window_selection='Nonoverlapping 0.5 s analysis tiles; conservative, not exhaustive'),
        tool=dict(source_sha256=digest(__file__), pyulog_version=version('pyulog')),
        inputs=[], sources=[], parameter_identification='NOT_RUN')
    seen = {}
    for index, path in enumerate(map(Path, paths)):
        entry = dict(input_index=index, path=str(path.resolve()), sha256=None, duplicate_of=None)
        result['inputs'].append(entry)
        report = dict(parse_status='FAIL', identification_data=dict(status='BLOCKED'))
        try:
            entry['sha256'] = digest(path)
            if entry['sha256'] in seen:
                entry['duplicate_of'], entry['source_index'] = seen[entry['sha256']]
                continue
            entry['source_index'] = len(result['sources'])
            seen[entry['sha256']] = (index, entry['source_index'])
            report.update(sha256=entry['sha256'], bytes=path.stat().st_size)
            # Parser warnings belong on stderr, keeping stdout valid JSON.
            with redirect_stdout(sys.stderr):
                log = ULog(str(path), list(TOPICS))
            report.update(parse_status='PASS', file_corruption=bool(log.file_corruption),
                complete_record_boundaries=record_boundary_complete(path),
                whole_flight_completeness='UNKNOWN: record boundaries cannot prove the beginning/end of a flight was recorded',
                firmware={key: log.msg_info_dict.get(key) for key in ('ver_sw', 'ver_hw', 'sys_name')},
                dropout_records=dict(count=len(log.dropouts),
                    reported_duration_sum_s=sum(drop.duration for drop in log.dropouts) / 1000.,
                    max_reported_ms=max((drop.duration for drop in log.dropouts), default=0),
                    largest_records=[dict(timestamp_us=int(drop.timestamp), duration_ms=int(drop.duration))
                        for drop in sorted(log.dropouts, key=lambda drop: drop.duration, reverse=True)[:10]],
                    note='Logger-reported durations, not an exact missing-sample fraction or FC stoppage'))
            flight = FlightLog.__new__(FlightLog)
            flight.path, flight.log = path, log
            try:
                flight.origin = int(flight.topic('actuator_motors')['timestamp'][0])
                report['origin_source'] = 'First actuator_motors.timestamp, matching FlightLog.sample'
            except (ValueError, KeyError, IndexError):
                # A recorded header origin permits diagnostic inventory only;
                # it cannot qualify data when the mandatory motor topic is absent.
                flight.origin = int(log.start_timestamp)
                report['origin_source'] = 'ULog header timestamp, diagnostics only: motor origin unavailable'
            report['origin_timestamp_us'] = flight.origin
            report['identification_data'] = quality_data(flight)
            if log.file_corruption or not report['complete_record_boundaries']:
                report['identification_data'].update(status='BLOCKED', reason='Corrupted or truncated recording')
                report['identification_data']['usable_intervals_s'] = []
        except (ValueError, KeyError, IndexError, TypeError, OSError, struct.error) as error:
            report['error'] = f'{type(error).__name__}: {error}'
        report.update(input_index=index, path=entry['path'])
        entry.setdefault('source_index', len(result['sources']))
        result['sources'].append(report)
    result['unique_source_count'] = len(seen)
    result['status'] = 'PASS' if result['sources'] and all(
        source['identification_data']['status'] == 'PASS' for source in result['sources']) else 'BLOCKED'
    return result


@dataclass
class Segment:
    label: str
    record: dict
    start: float
    stop: float
    values: dict
    warm_samples: int


def collect(logs, records, role):
    return [Segment(f'{record["id"]}_{index}', record, start, stop,
                    logs[record['id']].sample(start - WARMUP_S, stop, SAMPLE_S), round(WARMUP_S / SAMPLE_S))
            for record in records for index, (start, stop) in enumerate(record[role], 1)]


def identify(training, mass_kg):
    thrust_segments = [segment for segment in training if segment.record.get('fit_thrust', False)]
    targets = np.concatenate([mass_kg * segment.values['observed'][segment.warm_samples:, 0] for segment in thrust_segments])

    def curve_fit(tau):
        states = [lag(segment.values['command'], tau, SAMPLE_S)[segment.warm_samples:] for segment in thrust_segments]
        design = np.concatenate([np.column_stack([state.sum(axis=1), (state**2).sum(axis=1)]) for state in states])
        fit = lsq_linear(design, targets, bounds=(0, np.inf))
        require(fit.success, 'Thrust curve optimizer failed')
        return float(np.mean((design @ fit.x - targets)**2)), fit.x

    optimizer = minimize_scalar(lambda tau: curve_fit(tau)[0], bounds=(.005, .1), method='bounded', options={'xatol': 1e-8})
    require(optimizer.success, 'Motor time constant optimizer failed')
    loss, coefficients = curve_fit(optimizer.x)
    rpm_target = np.concatenate([segment.values['rpm'][segment.warm_samples:] for segment in training]) / RPM_SCALE
    motors = []
    for index in range(4):
        def rpm_fit(tau):
            features = []
            for segment in training:
                command = segment.values['command'][:, index]
                values = np.column_stack([np.ones(len(command)), command, command**2,
                                          segment.values['voltage'] - VOLTAGE_REFERENCE])
                features.append(lag(values, tau, SAMPLE_S, initial_zero=False)[segment.warm_samples:])
            design = np.concatenate(features)
            coefficients = np.linalg.lstsq(design, rpm_target[:, index], rcond=None)[0]
            return float(np.mean((design @ coefficients - rpm_target[:, index])**2)), coefficients

        optimum = minimize_scalar(lambda tau: rpm_fit(tau)[0], bounds=(.002, .1), method='bounded', options={'xatol': 1e-8})
        require(optimum.success, 'RPM optimizer failed')
        error, coefficients_rpm = rpm_fit(optimum.x)
        motors.append(dict(tau_s=float(optimum.x), coefficients=coefficients_rpm.tolist(), train_rmse_rpm=float(np.sqrt(error) * RPM_SCALE)))
    speed_squared = np.concatenate([(segment.values['rpm'][segment.warm_samples:] / RPM_SCALE)**2 for segment in training])
    forces = np.concatenate([mass_kg * segment.values['observed'][segment.warm_samples:, 0] for segment in training])
    summed = speed_squared.sum(axis=1)
    coefficient = float(summed @ forces / (summed @ summed))
    require(coefficient > 0, 'Nonpositive RPM thrust coefficient')
    return dict(status='fitted_candidate_not_promoted', training_only=True,
                thrust_polynomial_N=[0., *coefficients.tolist()], motor_tau_s=float(optimizer.x),
                thrust_train_rmse_N=float(np.sqrt(loss)), rpm_models=motors,
                rpm_thrust_N_per_25000rpm_squared=coefficient,
                individual_force_design_condition=float(np.linalg.cond(speed_squared)),
                assumptions={'inertia_and_com': 'existing model placeholders; not fitted',
                             'yaw': 'existing reaction torque coefficient; not fitted',
                             'rpm_to_force': 'shared coefficient, not measured individual thrust',
                             'motor_or_com_attribution': 'UNRESOLVED: RPM does not independently measure thrust',
                             'timing': 'effective lag estimated at 5 ms; not identical to sysid.tools export'})


def rebuilt_inertia(path, mass_kg):
    metadata = json.loads(path.read_text())
    transform = np.array(metadata['cad_to_body'])
    require(np.allclose(transform @ transform.T, np.eye(3)) and np.isclose(np.linalg.det(transform), 1), 'Invalid CAD rotation')
    masses = np.array([part['mass_kg'] for part in metadata['parts']] + [metadata['extra_mass_kg']])
    centers = np.array([part['center_body_m'] for part in metadata['parts']] + [[0., 0., 0.]])
    tensors = [transform @ np.array(part['inertia_kg_m2']) @ transform.T for part in metadata['parts']]
    require(metadata['extra_mass_model'] == 'point mass at combined COM, zero intrinsic inertia', 'Unsupported extra mass model')
    require(np.isclose(masses.sum(), metadata['total_mass_kg']) and np.allclose(masses @ centers, 0, atol=1e-12), 'CAD mass or COM mismatch')
    source = sum(tensors) + np.einsum('n,nij->ij', masses, np.sum(centers**2, axis=1)[:, None, None] * np.eye(3) - centers[:, :, None] * centers[:, None, :])
    require(np.allclose(source, metadata['inertia_body_kg_m2'], atol=1e-14, rtol=0), 'CAD tensor rebuild mismatch')
    return source * (mass_kg / masses.sum())


def load_profile(path):
    spec = importlib.util.spec_from_file_location('ulog_selected_profile', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compile_model(profile, geometry, tensor=None):
    scene = profile.compose_scene()
    body = scene.find('worldbody/body')
    if geometry == 'cad':
        for index, site in enumerate(profile.CAD_ROTORS_IN_PX4_ORDER, 1):
            body.find(f"site[@name='px4_rotor_{index}']").set('pos', body.find(f"site[@name='{site}']").get('pos'))
    if tensor is not None:
        inertial = body.find('inertial')
        inertial.attrib.pop('diaginertia')
        inertial.attrib.pop('quat', None)
        inertial.set('fullinertia', ' '.join(str(tensor[row, column]) for row, column in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))))
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding='unicode'))
    require(model.nq == 7 and model.nv == 6 and model.nu == 4 and np.allclose(model.body('uav').ipos, 0), 'Requires one free quadrotor with COM at origin')
    return model


def replay(model, dense, force, measured, times):
    require(force.shape == dense['command'].shape and np.isfinite(force).all(), 'Invalid force schedule')
    require(np.all(force >= model.actuator_ctrlrange[:, 0]) and np.all(force <= model.actuator_ctrlrange[:, 1]), 'Force would clip; refusing replay')
    step = model.opt.timestep
    warm = round(WARMUP_S / step)
    stride = round(SAMPLE_S / step)
    require(np.isclose(step * stride, SAMPLE_S), 'Model step must divide sample step')
    np.testing.assert_allclose(dense['time'][warm::stride], times, atol=1e-9, rtol=0)
    data = mujoco.MjData(model)
    data.qpos[2] = 250.
    data.qpos[3] = 1.
    for index in range(warm):
        data.ctrl[:] = force[index]
        mujoco.mj_step(model, data)
        require(data.ncon == 0, 'Contact during warmup')
    data.qpos[:3] = [0., 0., 250.]
    data.qpos[3:7] = Rotation.from_matrix(dense['rotation'][warm]).as_quat(scalar_first=True)
    data.qvel[:3] = 0.
    data.qvel[3:6] = measured[0, 2:]
    data.time = 0.
    mujoco.mj_forward(model, data)
    simulated = np.empty_like(measured)
    torque = np.empty((len(times), 3))
    for index in range(warm, len(force)):
        on_sample = (index - warm) % stride == 0
        if on_sample:
            row = (index - warm) // stride
            rate = data.qvel[3:6].copy()
            rotation = Rotation.from_quat(data.qpos[3:7], scalar_first=True).as_matrix()
        data.ctrl[:] = force[index]
        mujoco.mj_step(model, data)
        require(data.ncon == 0, 'Contact during replay')
        if on_sample:
            specific = rotation.T @ (data.qacc[:3] - model.opt.gravity)
            simulated[row] = [specific[2], data.qacc[2], *rate]
            torque[row] = data.qfrc_actuator[3:6]
    require(np.isfinite(simulated).all(), 'Nonfinite simulation')
    axes = Rotation.from_quat(model.body('uav').iquat, scalar_first=True).as_matrix()
    tensor = axes @ np.diag(model.body('uav').inertia) @ axes.T
    duration = times[-1] - times[0]

    def implied(rates):
        return (tensor @ (rates[-1] - rates[0]) + np.trapezoid(np.cross(rates, rates @ tensor.T), times, axis=0)) / duration

    mean_torque = np.trapezoid(torque, times, axis=0) / duration
    balance = mean_torque - implied(simulated[:, 2:])
    require(np.max(np.abs(balance)) < 1e-5, 'Simulation torque balance check failed')
    early = times <= times[0] + .25 + 1e-9
    result = dict(samples=len(times), metrics={name: metrics(actual, predicted) for name, actual, predicted in zip(CHANNELS, measured.T, simulated.T)},
                  first_250ms={name: metrics(actual[early], predicted[early]) for name, actual, predicted in zip(CHANNELS, measured.T, simulated.T)},
                  mean_torque_excess_Nm=(mean_torque - implied(measured[:, 2:])).tolist(), torque_balance_error_Nm=balance.tolist())
    return simulated, torque, result


def plot_segment(path, times, actual, predicted):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(CHANNELS), 1, figsize=(10, 11), sharex=True, layout='constrained')
    for index, axis in enumerate(axes):
        axis.plot(times, actual[:, index], 'k', label='Flight log', linewidth=1.4)
        for name, values in predicted.items():
            axis.plot(times, values[:, index], label=name, linewidth=.9)
        axis.set_ylabel(CHANNELS[index], fontsize=8)
        axis.grid(alpha=.25)
    axes[0].legend(fontsize=7, ncol=2)
    axes[-1].set_xlabel('Seconds since first actuator_motors publication')
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_motors(path, times, command, measured_rpm, predicted_rpm, original_force, esc_force):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(4, 2, sharex=True, figsize=(11, 9), layout='constrained')
    for index, (speed, force) in enumerate(axes):
        speed.plot(times, measured_rpm[:, index], label='ESC RPM', linewidth=1.)
        speed.plot(times, predicted_rpm[:, index], label='Command + voltage prediction', linewidth=1.)
        drive = speed.twinx()
        drive.plot(times, command[:, index], color='gray', alpha=.4, linewidth=.6)
        drive.set_ylabel('Command', fontsize=8)
        drive.set_ylim(0, 1)
        speed.set_ylabel(f'M{index + 1} RPM')
        force.plot(times, original_force[:, index], label='Original command curve')
        force.plot(times, esc_force[:, index], label='ESC + common coefficient')
        force.set_ylabel('Estimated thrust (N)')
        speed.grid(alpha=.2)
        force.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7)
    axes[0, 1].legend(fontsize=7)
    for axis in axes[-1]:
        axis.set_xlabel('Seconds since first actuator_motors publication')
    figure.suptitle('Motor comparison: RPM measured; individual thrust inferred, not measured')
    figure.savefig(path, dpi=120)
    plt.close(figure)


def run(manifest, output):
    manifest = Path(manifest).resolve()
    config = json.loads(manifest.read_text())
    validate_manifest(config)
    base = manifest.parent
    output = Path(output).resolve()
    require(not output.exists(), 'Output already exists; use a new run directory')
    protected = {(base / name).resolve(): expected for name, expected in config['protected_sha256'].items()}
    sources = {(base / record['path']).resolve(): record['sha256'] for record in config['logs']}
    require(len(sources) == len(config['logs']), 'Do not use the same ULog twice under different ids')
    profile_path = (base / config['profile']).resolve()
    mass_path = (base / config['mass_properties']).resolve() if config.get('mass_properties') else None
    require(profile_path in protected and profile_path.with_name('profile.xml') in protected, 'Pin profile.py and profile.xml')
    if mass_path is not None:
        require(mass_path in protected, 'Pin mass properties')

    def verify():
        for path, expected in {**protected, **sources}.items():
            require(digest(path) == expected, f'SHA-256 mismatch: {path}')

    verify()
    profile = load_profile(profile_path)
    require(Path(profile.ASM2_PROXY).resolve() in protected, 'Pin the shared ASM2 XML')
    models = {name: compile_model(profile, geometry) for name, geometry in
              (('baseline_log', 'log'), ('baseline_cad', 'cad'), ('fitted_cad', 'cad'), ('esc_cad', 'cad'))}
    if mass_path is not None:
        models['esc_cad_inertia'] = compile_model(profile, 'cad', rebuilt_inertia(mass_path, config['mass_kg']))
    require(np.isclose(models['baseline_log'].body('uav').mass[0], config['mass_kg']), 'Declared mass differs from selected model')
    logs = {record['id']: FlightLog(base / record['path']) for record in config['logs']}
    geometry = np.array([models['baseline_log'].site(f'px4_rotor_{index}').pos for index in range(1, 5)])
    for flight in logs.values():
        parameters = flight.log.initial_parameters
        keys = {f'CA_ROTOR{index}_P{axis}' for index in range(4) for axis in 'XYZ'}
        require(not any(key in keys for _, key, _ in flight.log.changed_parameters), 'Rotor geometry changed during flight')
        positions = np.array([[parameters[f'CA_ROTOR{index}_P{axis}'] for axis in 'XYZ'] for index in range(4)]) @ FLU_FROM_FRD
        require(np.allclose(positions, geometry, atol=2e-9, rtol=0), 'Log/model rotor positions differ; review explicitly before reusing this profile')
    training = collect(logs, config['logs'], 'fit')
    fitted = identify(training, config['mass_kg'])
    output.mkdir(parents=True)
    resolved_config = {**config, 'profile': str(profile_path),
                       'protected_sha256': {str(path): expected for path, expected in protected.items()},
                       'logs': [{**record, 'path': str((base / record['path']).resolve())} for record in config['logs']]}
    if mass_path is not None:
        resolved_config['mass_properties'] = str(mass_path)
    write_json(output / 'manifest.json', resolved_config)
    write_json(output / 'inventory.json', {name: flight.inspect() for name, flight in logs.items()})
    write_json(output / 'fitted.json', fitted)
    frozen_hash = digest(output / 'fitted.json')
    print('Fit frozen; validating held-out segments.', flush=True)
    heldout = collect(logs, config['logs'], 'validation')
    results = {}
    for segment in heldout:
        flight = logs[segment.record['id']]
        warm = segment.warm_samples
        times = segment.values['time'][warm:]
        measured = segment.values['observed'][warm:]
        step = models['baseline_log'].opt.timestep
        dense = flight.sample(segment.start - WARMUP_S, segment.stop, step)
        schedules = {}
        original_curve = models['baseline_log'].numeric('thrust_polynomial_N').data.copy()
        original_tau = float(models['baseline_log'].numeric('motor_time_constant_s').data[0])
        for name, curve, tau in [('baseline_log', original_curve, original_tau), ('fitted_cad', fitted['thrust_polynomial_N'], fitted['motor_tau_s'])]:
            state = lag(dense['command'], tau, step)
            schedules[name] = np.polynomial.polynomial.polyval(state, curve)
        schedules['baseline_cad'] = schedules['baseline_log']
        schedules['esc_cad'] = (dense['rpm'] / RPM_SCALE)**2 * fitted['rpm_thrust_N_per_25000rpm_squared']
        schedules['esc_cad_inertia'] = schedules['esc_cad']
        predicted = {}
        segment_results = {}
        columns = [times, measured, segment.values['command'][warm:], segment.values['rpm'][warm:], segment.values['voltage'][warm:]]
        header = ['time_s', *[f'log_{name}' for name in CHANNELS], *[f'command_m{index}' for index in range(1, 5)], *[f'esc_rpm_m{index}' for index in range(1, 5)], 'voltage_V']
        for name, model in models.items():
            values, torque, result = replay(model, dense, schedules[name], measured, times)
            predicted[name] = values
            segment_results[name] = result
            sampled_force = schedules[name][round(WARMUP_S / step)::round(SAMPLE_S / step)]
            columns.extend([values, torque, sampled_force])
            header.extend([*[f'{name}_{channel}' for channel in CHANNELS], *[f'{name}_torque_{axis}_Nm' for axis in 'xyz'],
                           *[f'{name}_thrust_m{index}_N' for index in range(1, 5)]])
        rpm_metrics = []
        rpm_predictions = []
        for index, motor in enumerate(fitted['rpm_models']):
            command = dense['command'][:, index]
            features = np.column_stack([np.ones(len(command)), command, command**2, dense['voltage'] - VOLTAGE_REFERENCE])
            speed = lag(features @ motor['coefficients'], motor['tau_s'], step, initial_zero=False) * RPM_SCALE
            speed = speed[round(WARMUP_S / step)::round(SAMPLE_S / step)]
            rpm_metrics.append(metrics(segment.values['rpm'][warm:, index], speed))
            rpm_predictions.append(speed)
            columns.append(speed)
            header.append(f'predicted_rpm_m{index + 1}')
        np.savetxt(output / f'{segment.label}.csv', np.column_stack(columns), delimiter=',', header=','.join(header), comments='', fmt='%.12g')
        plot_segment(output / f'{segment.label}.png', times, measured, predicted)
        sample_slice = slice(round(WARMUP_S / step), None, round(SAMPLE_S / step))
        plot_motors(output / f'{segment.label}_motors.png', times, segment.values['command'][warm:], segment.values['rpm'][warm:],
                    np.array(rpm_predictions).T, schedules['baseline_log'][sample_slice], schedules['esc_cad'][sample_slice])
        results[segment.label] = dict(start_s=segment.start, stop_s=segment.stop, rpm_metrics=rpm_metrics,
                                      data_gaps_s=segment.values['max_gap_s'], replay=segment_results)
        print(segment.label, 'complete', flush=True)
    verify()
    require(digest(output / 'fitted.json') == frozen_hash, 'Fit changed during validation')
    pooled = {name: {channel: float(np.sqrt(sum(item['replay'][name]['samples'] * item['replay'][name]['metrics'][channel]['rmse']**2
                        for item in results.values()) / sum(item['replay'][name]['samples'] for item in results.values())))
                    for channel in CHANNELS} for name in models}
    summary = dict(passed=True, passed_scope='offline workflow completed; NOT a flight-model accuracy qualification',
                   model_accuracy_status='NOT_QUALIFIED', candidate_promoted=False, mode='headless_recorded_input_replay',
                   mujoco_version=mujoco.__version__, pipeline_sha256=digest(__file__), manifest_sha256=digest(manifest),
                   fitted_sha256=frozen_hash, protected_sources={str(path): digest(path) for path in protected},
                   logs={str(path): digest(path) for path in sources}, total_validation_s=sum(item['stop_s'] - item['start_s'] for item in results.values()),
                   pooled_rmse=pooled, segments=results)
    write_json(output / 'summary.json', summary)
    report = ['# ULog → 擬合候選 → 留段重播', '', '**流程完成；模型準確性未驗收，未升版。**', '',
              f'共 {len(results)} 個留段，{summary["total_validation_s"]:.1f} s。參數先凍結，再驗證；輸入和正式模型雜湊不變。', '',
              '| 留段／候選 | 世界垂直 RMSE (m/s²) | 橫滾 (rad/s) | 俯仰 (rad/s) | 偏航 (rad/s) |', '|---|---:|---:|---:|---:|']
    for label, item in results.items():
        for name, case in item['replay'].items():
            errors = [case['metrics'][channel]['rmse'] for channel in CHANNELS[1:]]
            report.append(f'| [{label}]({label}.png) / {name} | ' + ' | '.join(f'{error:.3f}' for error in errors) + ' |')
    report.extend(['', '## 合併誤差與校正優先順序', '',
                   '| 候選 | 機身比力 RMSE (m/s²) | 俯仰 RMSE (rad/s) |', '|---|---:|---:|'])
    for name, errors in pooled.items():
        report.append(f'| {name} | {errors[CHANNELS[0]]:.3f} | {errors[CHANNELS[3]]:.3f} |')
    report.extend(['', '先查分馬達推力差／俯仰配平，再看慣量；偏航需獨立檢查配平及扭矩比例。',
                   '總推力改善不代表姿態準確；若 CAD 慣量讓俯仰變差，不自動採用或反過來調大慣量壓住漂移。',
                   '', '## 解讀限制', '', '- baseline_log：原日誌力臂、原曲線、原占位慣量；baseline_cad：只換 CAD 力臂。',
                   '- fitted_cad：CAD 力臂＋這次從擬合段辨識的曲線及時間常數，慣量不變。',
                   '- esc_cad：以實測 RPM 推算推力的診斷，不是只餵馬達指令的預測。',
                   '- esc_cad_inertia（若有）：維持重心，假設逐件重量同比例調整得到完整慣量；不是量測。',
                   '- 每段只在起點注入實機姿態及角速度；前 0.3 s 初始化，之後不重置。世界垂直含姿態漂移影響。',
                   '- RPM 不是逐顆推力量測；重心／分馬達推力仍不可唯一分離。慣量、偏航比例與阻尼未擬合。',
                   '- 新日誌必須重審機架、電池、馬達映射、時間戳、缺訊和擬合／留段；不自動沿用舊時間段。',
                   '- 這是本地可重跑辨識，不是 sysid.tools 官方匯出；不把多秒開迴路誤差當慣量的唯一辨識依據。',
                   '', '參數：[fitted.json](fitted.json)；數值：[summary.json](summary.json)；每段另有 CSV、響應 PNG 和 `_motors.png`。'])
    (output / 'report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    inspect_parser = subparsers.add_parser('inspect', help='Inventory a new ULog before selecting fit/validation spans')
    inspect_parser.add_argument('log', type=Path)
    quality_parser = subparsers.add_parser('quality', help='Duplicate-aware, read-only identification data quality check')
    quality_parser.add_argument('logs', nargs='+', type=Path)
    quality_parser.add_argument('--out', type=Path, help='New JSON report path (never overwrite evidence)')
    run_parser = subparsers.add_parser('run', help='Fit and validate an explicit batch manifest')
    run_parser.add_argument('manifest', type=Path)
    run_parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'inspect':
            print(json.dumps(FlightLog(args.log).inspect(), indent=2, allow_nan=False))
        elif args.command == 'quality':
            if args.out:
                require(not args.out.exists(), f'Output already exists: {args.out}')
            result = quality_logs(args.logs)
            if args.out:
                write_json(args.out, result)
            print(json.dumps(result, indent=2, allow_nan=False))
            if result['status'] != 'PASS':
                parser.exit(2)
        else:
            run(args.manifest, args.out)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'ULog workflow refused: {error}\n')


if __name__ == '__main__':
    main()
