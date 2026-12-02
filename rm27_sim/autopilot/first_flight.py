"""Bounded PX4 fixture for a local or separately launched first-flight mission.

Uses registered ASM2 physics and the existing PX4 numerical flow/range model.
No real flight-controller link, image-based flow or hardware calibration claim.
"""
import argparse
import gzip
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import mujoco
import numpy as np

from rm27_sim.integration.field import expanded_root
from rm27_sim.autopilot.bridge.frames import to_ap, attitude_to_ap, specific_force


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


class ActuatorRecording:
    """Bounded command-only evidence from Runtime's actual application callback.

    The fresh Aircraft initializes MjData once before attachment. Its declared
    zero activation is an initial condition, never a sampled actuator truth or
    an inversion of a collective/rate command.
    """
    def __init__(self, stream, runtime, *, motor_order, provenance, max_wall_s):
        plant = runtime.plant
        self.stream = stream
        self.emitted_digest = hashlib.sha256()
        self.emitted_bytes = 0
        self.records = self.startup_records = 0
        self.end_sim_s = float(plant.data.time)
        if self.end_sim_s != 0.:
            raise ValueError('Actuator recording requires the complete prefix from fresh Aircraft time zero')
        self.max_records = int(np.ceil(max_wall_s/runtime.control_period)) + 1
        channels = [dict(hil_control_index=int(channel), actuator_name=plant.model.actuator(int(actuator)).name,
                        actuator_id=int(actuator), force_target_scale_N=float(maximum),
                        actuator_dyntype=int(plant.model.actuator_dyntype[actuator]),
                        actuator_dynprm=plant.model.actuator_dynprm[actuator].tolist())
                    for channel, actuator, maximum in zip(motor_order, plant.motors, plant.maximum, strict=True)]
        self.metadata = dict(record_type='metadata', schema_version=1,
            scope='SIMULATOR_APPLIED_MOTOR_COMMANDS_NOT_MEASURED_ROTOR_STATE',
            provenance=provenance, max_records=self.max_records,
            clocks=dict(source_time_usec='PX4_HIL_SOURCE_UNMAPPED_EPOCH',
                        apply_sim_s='MUJOCO_SIMULATION_TIME', host_monotonic_s='FIXTURE_HOST_MONOTONIC'),
            mapping=dict(hil_motor_order=list(motor_order), channels=channels, normalized_limits=[0., 1.],
                decode='first four HIL channels in MOTOR_ORDER; validated fractions clipped to [0,1]; disarmed outputs zero',
                apply='MuJoCo force target N = controls_normalized * force_target_scale_N; not measured force'),
            initial_activation=dict(source='DECLARED_FRESH_MJDATA_ZERO_INITIALIZATION',
                                    time_sim_s=0., values_N=[0.]*len(channels), measured=False),
            physics_dt_s=float(plant.model.opt.timestep), control_period_s=runtime.control_period)
        self._write(self.metadata)

    def _write(self, row):
        encoded = json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n'
        if self.stream.write(encoded) != len(encoded):
            raise OSError('Incomplete actuator command recording write')
        raw = encoded.encode('utf-8')
        self.emitted_digest.update(raw)
        self.emitted_bytes += len(raw)

    def __call__(self, record):
        if self.records >= self.max_records:
            raise RuntimeError('Actuator command recording exceeded the bounded fixture record budget')
        start, end = record['apply_start_sim_s'], record['apply_end_sim_s']
        if (record['application_index'] != self.records or start != self.end_sim_s or
                not np.isfinite(end) or end <= start):
            raise ValueError('Actuator command recording has an incomplete or unordered application prefix')
        self._write(dict(record_type='application', **record))
        self.records += 1
        self.startup_records += record['source_kind'] == 'STARTUP_ZERO'
        self.end_sim_s = end

    def summary(self, path, *, expected_end_sim_s, failure):
        # Compare closed storage with the exact emitted stream. Hashing only
        # whatever remains on disk would bless a truncated/corrupted prefix.
        expected_digest = self.emitted_digest.hexdigest()
        integrity = dict(persisted_sha256=None, persisted_bytes=None)
        try:
            persisted = Path(path).read_bytes()
            integrity.update(persisted_sha256=hashlib.sha256(persisted).hexdigest(),
                             persisted_bytes=len(persisted))
        except OSError as error:
            integrity['error'] = f'{type(error).__name__}: {error}'
        complete = bool(self.stream.closed and self.records and self.end_sim_s == expected_end_sim_s and
                        not failure and integrity['persisted_sha256'] == expected_digest and
                        integrity['persisted_bytes'] == self.emitted_bytes)
        return dict(status='PASS' if complete else 'FAIL', complete=complete, records=self.records,
            sha256=expected_digest, bytes=self.emitted_bytes, **integrity,
            startup_zero_records=self.startup_records, hil_records=self.records-self.startup_records,
            begin_sim_s=0., end_sim_s=self.end_sim_s, expected_end_sim_s=expected_end_sim_s,
            max_records=self.max_records, scope=self.metadata['scope'])


def mission_endpoint(args):
    """Only the explicitly selected companion receives this simulator's link."""
    external = getattr(args, 'external_mission', False)
    fixture = ipaddress.IPv4Address(getattr(args, 'fixture_host', '127.0.0.1'))
    mission = ipaddress.IPv4Address(getattr(args, 'mission_host', '127.0.0.1'))
    for address in (fixture, mission):
        if address.is_unspecified or address.is_multicast or address == ipaddress.IPv4Address('255.255.255.255'):
            raise ValueError('Mission endpoints require explicit unicast IPv4 addresses')
    if fixture.is_loopback != mission.is_loopback:
        raise ValueError('Both endpoints must be loopback or both reachable across the network')
    if fixture.is_loopback and (str(fixture) != '127.0.0.1' or str(mission) != '127.0.0.1'):
        raise ValueError('The local PX4 socket uses 127.0.0.1')
    if not external and (not fixture.is_loopback or not mission.is_loopback):
        raise ValueError('Network mission endpoints require --external-mission')
    if type(args.instance) is not int or not 0 <= args.instance <= 99:
        raise ValueError('instance must be 0..99')
    port = 19000 + args.instance * 2
    return dict(mode='external' if external else 'local_child', fixture_host=str(fixture),
        mission_host=str(mission), fixture_port=port, mission_port=port+1,
        mission_clock='shared_host_monotonic' if fixture.is_loopback else 'independent_host_monotonic')


def reference_endpoint(reference):
    """Verify this saved stationary-ended polynomial's displacement as data.

    No Non-RL code or truth is loaded. This deliberately verifies the endpoint
    of the supported saved continuation, not arbitrary composite references.
    """
    path = Path(reference['candidate_dir']) / 'trace.jsonl.gz'
    if sha(path) != reference['expected_trace_sha256']:
        raise ValueError('saved_reference_trace_hash_mismatch')
    record = None
    with gzip.open(path, 'rt') as source:
        for line in source:
            candidate = json.loads(line).get('continuation_reference')
            if candidate is not None:
                record = candidate
                break
    if not isinstance(record, dict):
        raise ValueError('saved_continuation_reference_missing')
    c = np.asarray(record['polynomial_coefficients'], float)
    previous = record.get('previous')
    old = np.asarray(previous['polynomial_coefficients'], float) if isinstance(previous, dict) else None
    duration = float(reference['motion_duration_s'])
    hold = float(reference['hold_duration_s'])
    tolerance = float(reference['position_tolerance_m'])
    displacement = np.asarray(reference['displacement_saved_m'], float)
    if (c.shape != (8, 3) or displacement.shape != (3,) or
            not np.isfinite(np.r_[c.ravel(), displacement, duration, hold, tolerance]).all() or
            duration <= 0 or hold <= 0 or not 0 < tolerance <= .01):
        raise ValueError('invalid_reference_endpoint_configuration')
    if (any(record.get(name) is not None for name in
            ('forward_segments', 'forward_axis', 'vertical_segments', 'deferred_reference', 'noncontact_prefix')) or
            old is None or old.shape != c.shape or not np.isfinite(old).all() or
            not np.allclose(old[1:], 0., rtol=0, atol=1e-12) or
            not np.allclose(old[0], c[0], rtol=0, atol=1e-12) or
            any(previous.get(name) is not None for name in
                ('previous', 'previous_start_s', 'forward_segments', 'vertical_segments', 'deferred_reference', 'noncontact_prefix'))):
        raise ValueError('unsupported_saved_reference_endpoint')
    timing = np.asarray([record[name] for name in
                         ('polynomial_duration_s', 'blend_s', 'blend_delay_s', 'start_s', 'end_s')], float)
    if (not np.isfinite(timing).all() or not np.isclose(timing[0], duration, rtol=0, atol=1e-10) or
            np.any(timing[1:4] < 0) or timing[1] + timing[2] > duration or
            timing[4] - timing[3] + 1e-9 < duration + hold):
        raise ValueError('saved_reference_timing_mismatch')
    # Stationary tail: the reference may continue beyond its polynomial, so an
    # endpoint alone does not establish a hold without checking its derivatives.
    for derivative in (1, 2, 3):
        factors = np.array([np.prod(np.arange(k-derivative+1, k+1)) for k in range(derivative, 8)])
        if not np.allclose(factors @ c[derivative:], 0., rtol=0, atol=1e-9):
            raise ValueError('saved_reference_endpoint_not_stationary')
    actual = c.sum(axis=0) - c[0]
    if not np.allclose(actual, displacement, rtol=0, atol=1e-9):
        raise ValueError('saved_reference_displacement_mismatch')
    return actual, duration, hold, tolerance


def rate_adapter_fixture_identity(adapter, settings, *, firmware, firmware_commit, aircraft, plant_identity):
    """Bind declared controller data to this fixture's local binary and model.

    The mission validates the selected model identity against its implementation.
    Sim consumes data only, without importing the controller or its producer.
    This is a local file check, not attestation of a remote flight controller.
    """
    if (not isinstance(adapter, dict) or set(adapter) != {'profile', 'model_sha256', 'model_identity'}
            or not isinstance(adapter['profile'], str) or not adapter['profile']):
        raise ValueError('rate_adapter_requires_explicit_profile_and_model_identity')
    identity = adapter['model_identity']
    if not isinstance(identity, dict) or identity.get('profile') != adapter['profile']:
        raise ValueError('rate_adapter_model_identity_missing')
    encoded = json.dumps(identity, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if len(encoded) > 65536 or hashlib.sha256(encoded).hexdigest() != adapter['model_sha256']:
        raise ValueError('rate_adapter_model_identity_digest_mismatch')
    binary = Path(firmware) / 'build/px4_sitl_default/bin/px4'
    binary_hash = sha(binary)
    if firmware_commit != identity['firmware_commit'] or binary_hash != identity['binary_sha256']:
        raise ValueError('rate_adapter_local_firmware_identity_mismatch')
    registry_path = Path(aircraft).resolve()
    registry = json.loads(registry_path.read_text())
    metadata_path = (registry_path.parent / registry['plant_metadata']).resolve()
    registry_hash, metadata_hash = sha(registry_path), sha(metadata_path)
    expected_metadata = identity['metadata']
    if (registry_hash != expected_metadata['registry_sha256'] or
            metadata_hash != expected_metadata['sha256'] or
            plant_identity['source_sha256'].get(str(registry_path)) != registry_hash or
            plant_identity['source_sha256'].get(str(metadata_path)) != metadata_hash):
        raise ValueError('rate_adapter_actual_aircraft_identity_mismatch')
    if (settings['rate_hz'] != identity['control_rate_hz'] or
            plant_identity['physics_dt_s'] != identity['physics_dt_s']):
        raise ValueError('rate_adapter_execution_period_mismatch')
    return dict(profile=adapter['profile'], model_sha256=adapter['model_sha256'],
        firmware_commit=firmware_commit, local_binary_sha256=binary_hash,
        aircraft_registry_sha256=registry_hash, plant_metadata_sha256=metadata_hash,
        control_rate_hz=settings['rate_hz'], physics_dt_s=plant_identity['physics_dt_s'],
        scope='LOCAL_FIXTURE_FILES_NOT_REMOTE_BINARY_ATTESTATION')


def assess_output(output, result=None):
    """Collect the unchanged mission's files; separate clocks cannot certify holds."""
    output = Path(output)
    if result is None:
        result = json.loads((output/'summary.json').read_text())
        if result.get('execution', {}).get('mode') != 'external':
            raise ValueError('--assess-output only collects an external-mission fixture')
    actuator_recording = result.get('actuator_recording')
    known_failure = bool(result.get('failure') or result.get('runner_unchanged') is False or
                         actuator_recording and actuator_recording['status'] == 'FAIL')
    result.update(passed=False, status='FAIL' if known_failure else 'BLOCKED')
    for key in ('evidence_error', 'evidence_status', 'mission', 'fusion', 'sampled_physics', 'evidence_sha256'):
        result.pop(key, None)
    try:
        expected = json.loads((output/'mission-config.json').read_text())
        mission = json.loads((output/'mission/summary.json').read_text())
        if mission.get('config') != expected:
            raise ValueError('mission_configuration_does_not_match_fixture')
        if (not mission.get('sources_unchanged') or
                mission.get('source_sha256') != expected['admission']['source_sha256']):
            raise ValueError('mission_source_identity_does_not_match_fixture')
        result['mission'] = mission
        result['fusion'] = fusion_evidence(output/'px4')
        if result.get('execution', {}).get('mission_clock') == 'independent_host_monotonic':
            result['sampled_physics'] = dict(passed=False, status='BLOCKED',
                reason='cross_host_decision_clock_not_mapped',
                scope='Mission host monotonic timestamps are not simulator host timestamps')
        else:
            trace = [json.loads(line) for line in (output/'mission/trace.jsonl').read_text().splitlines()]
            recorded = [json.loads(line) for line in (output/'truth.jsonl').read_text().splitlines()]
            result['sampled_physics'] = assess_recording(mission, trace, recorded,
                model_info=json.loads((output/'model.json').read_text()))
        result['evidence_sha256'] = {name: sha(output/name) for name in ('mission/summary.json',
            'mission/trace.jsonl', 'truth.jsonl', 'model.json', 'mission-config.json', 'parameters.txt')}
        if actuator_recording is not None:
            journal = (output/'actuator_commands.jsonl').read_bytes()
            digest = hashlib.sha256(journal).hexdigest()
            if digest != actuator_recording.get('sha256') or len(journal) != actuator_recording.get('bytes'):
                raise ValueError('actuator_command_recording_digest_mismatch')
            result['evidence_sha256']['actuator_commands.jsonl'] = digest
        result['passed'] = bool(mission.get('passed') and result['sampled_physics']['passed']
            and result['fusion']['passed'] and result.get('runner_unchanged') and not result.get('failure'))
        if actuator_recording is not None:
            result['passed'] &= actuator_recording['status'] == 'PASS' and actuator_recording.get('complete') is True
        if expected.get('visual'):
            result['passed'] &= result.get('visual_sensor', {}).get('passed') is True
        if expected.get('rate_response'):
            result['scope'] = 'Rate response diagnostic lifecycle and sampled endpoints; response requires separate ULog assessment'
            result['rate_response_assessment'] = 'NOT_RUN_BY_LIFECYCLE_FIXTURE'
        if result['passed']:
            result['status'] = 'PASS'
        elif (known_failure or not mission.get('passed') or not result.get('runner_unchanged') or
                any(result[name]['status'] == 'FAIL' for name in ('fusion', 'sampled_physics')) or
                expected.get('visual') and result.get('visual_sensor', {}).get('passed') is False):
            result['status'] = 'FAIL'
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        result.update(evidence_status='BLOCKED', evidence_error=f'{type(error).__name__}: {error}')
    save(output/'summary.json', result)
    return result


def assess_recording(mission, trace, truth, *, model_info=None):
    """Check complete sampled first-flight evidence, never continuous clearance."""
    result = dict(passed=False, status='BLOCKED', samples=len(truth), endpoints={})
    try:
        visual = mission['config'].get('visual')
        reference = mission['config'].get('reference')
        rate_response = mission['config'].get('rate_response')
        if sum(value is not None for value in (visual, reference, rate_response)) > 1:
            raise ValueError('conflicting_mission_routes')
        phases = [r['phase'] for r in trace]
        reference_handover = reference is not None and 'rate_handover' in mission.get('reference', {})
        route_phases = (('RATE_HANDOVER', 'RATE_RESPONSE') if rate_response is not None else
                        ('RATE_HANDOVER', 'REFERENCE') if reference_handover else
                        ('REFERENCE',) if reference is not None else ('FORWARD',))
        required = (('PRIME', 'TAKEOFF', 'HOLD', 'ACQUIRE', 'ALIGN', 'APPROACH',
                     'OBSERVE', 'RETREAT', 'SETTLE', 'LAND', 'COMPLETE') if visual else
                    ('PRIME', 'TAKEOFF', 'HOLD', *route_phases,
                     'SETTLE', 'LAND', 'COMPLETE'))
        if not mission.get('passed') or any(p not in phases for p in required):
            raise ValueError('incomplete_mission_coverage')
        starts = [phases.index(p) for p in required]
        if starts != sorted(starts):
            raise ValueError('invalid_phase_order')
        config = mission['config']['mission']
        if model_info is not None and not isinstance(model_info, dict):
            raise ValueError('invalid_model_metadata')
        native = model_info.get('native_scene') if model_info is not None else None
        if model_info is not None and 'native_scene' in model_info and not isinstance(native, dict):
            raise ValueError('invalid_native_scene_metadata')
        ground_z = float(native['ground_z_m']) if native is not None else 0.
        if not np.isfinite(ground_z):
            raise ValueError('invalid_ground_reference')
        hover_z = ground_z + config['height_m']
        trace_times = np.asarray([r['elapsed_s'] for r in trace], float)
        wall = np.asarray([r['wall_monotonic_s'] for r in truth], float)
        physical = np.asarray([r['timestamp'] for r in truth], float)
        clocks = (('mission', trace_times, config['max_loop_gap_s']),
                  ('truth_wall', wall, .1), ('truth_physical', physical, .1))
        for name, values, gap in clocks:
            if len(values) < 2 or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
                raise ValueError('incomplete_or_invalid_clock:' + name)
        relevant = trace[starts[0]:starts[-1]+1]
        receipts = np.asarray([r['state']['receipts']['position'] for r in relevant], float)
        if not np.isfinite(receipts).all() or np.any(np.diff(receipts) < 0):
            raise ValueError('invalid_position_receipt_clock')
        if (np.any(np.diff(receipts) > config['state_ttl_s']) or
                np.ptp(receipts-trace_times[starts[0]:starts[-1]+1]) > config['state_ttl_s']):
            raise ValueError('stale_position_receipt_coverage')
        if len({r['state']['epoch'] for r in relevant}) != 1:
            raise ValueError('mission_epoch_changed')
        if wall[0] > receipts[0] or wall[-1] < receipts[-1] - .1:
            raise ValueError('incomplete_mission_truth')
        region = (wall >= receipts[0]) & (wall <= receipts[-1])
        offsets = wall[region] - physical[region]
        if len(offsets) < 2:
            raise ValueError('insufficient_clock_mapping_evidence')
        # Two 20 Hz recording intervals are the existing coverage budget.
        # A constant origin offset is allowed; changing clock rates are not.
        result['clock_offset_spread_s'] = float(np.ptp(offsets))
        if result['clock_offset_spread_s'] > .1:
            result.update(status='FAIL', reason='host_physics_clock_drift')
            return result
        for name, values, gap in clocks:
            if np.any(np.diff(values) > gap + 1e-9):
                raise ValueError('incomplete_clock_coverage:' + name)
        # Decision time is recorded by the mission process. A receipt is the
        # age of its input, not the time at which it evaluated the hold gate.
        decisions = np.asarray([r['evaluated_monotonic_s'] for r in trace], float)
        if (not np.isfinite(decisions).all() or np.any(np.diff(decisions) <= 0)
                or not np.allclose(decisions-trace_times, mission['started_monotonic_s'], rtol=0, atol=1e-8)):
            raise ValueError('invalid_recorded_decision_clock')
        ages = decisions[starts[0]:starts[-1]+1]-receipts
        if np.any(ages < 0) or np.any(ages > config['state_ttl_s']):
            raise ValueError('stale_position_at_decision')
        rows = [r['truth'] for r in truth]
        p = np.asarray([r['position_nwu'] for r in rows], float)
        v = np.asarray([r['velocity_nwu'] for r in rows], float)
        q = np.asarray([r['quaternion_flu_to_nwu'] for r in rows], float)
        if (p.shape != (len(rows), 3) or v.shape != p.shape or q.shape != (len(rows), 4)
                or not np.isfinite(np.r_[p.ravel(), v.ravel(), q.ravel()]).all()
                or not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5)):
            raise ValueError('invalid_truth_state')
        if native is not None:
            carriage = np.asarray([r['native_carriage_position_m'] for r in rows], float)
            if carriage.shape != (len(rows),) or not np.isfinite(carriage).all():
                raise ValueError('invalid_native_carriage_evidence')
            maximum = float(np.abs(carriage).max())
            result['fixed_map_consistency'] = dict(
                scope='sampled native carriage position; not continuous fixed-map proof',
                samples=len(carriage), max_abs_position_m=maximum, tolerance_m=1e-6,
                passed=maximum <= 1e-6, status='PASS' if maximum <= 1e-6 else 'FAIL')
            if maximum > 1e-6:
                result.update(status='FAIL', reason='native_carriage_moved')
                return result
        origin = relevant[0]['state']
        initial_stamp = decisions[starts[0]]
        initial_index = int(np.argmin(abs(wall-initial_stamp)))
        if abs(wall[initial_index]-initial_stamp) > .1:
            raise ValueError('missing_initial_truth')
        initial, yaw = p[initial_index], origin['yaw']
        if not np.isfinite(yaw):
            raise ValueError('invalid_initial_yaw')
        native_yaw = np.arctan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]), 1-2*(q[:, 2]**2+q[:, 3]**2))
        endpoint_goals = [('FORWARD', 'HOLD', initial[:2]),
                          ('LAND', 'SETTLE', initial[:2] + config['distance_m'] * np.array([np.cos(yaw), -np.sin(yaw)]))]
        if rate_response is not None:
            endpoint_goals = [('RATE_HANDOVER', 'HOLD', initial[:2]), ('LAND', 'SETTLE', initial[:2])]
        if visual:
            target = visual['target_map']
            local_center = np.asarray(target['position_ned_m'], float)
            local_normal = np.asarray(target['front_normal_ned'], float)
            distance = float(target['stand_off_m'])
            if (local_center.shape != (3,) or local_normal.shape != (3,)
                    or not np.isfinite(np.r_[local_center, local_normal, distance]).all() or distance <= 0):
                raise ValueError('invalid_visual_target_map')
            rotation = np.diag([1., -1., -1.])
            if native is None:
                center, normal = rotation @ local_center, rotation @ local_normal
            else:
                target_world, registration = native['target_world'], native['frame_registration']
                center = np.asarray(target_world['position_nwu_m'], float)
                normal = np.asarray(target_world['front_normal_nwu'], float)
                world_origin = np.asarray(registration['world_reference_nwu_m'], float)
                local_origin = np.asarray(registration['local_reference_ned_m'], float)
                recorded_rotation = np.asarray(registration['rotation_nwu_to_ned'], float)
                if (any(value.shape != (3,) for value in (center, normal, world_origin, local_origin))
                        or recorded_rotation.shape != (3, 3)
                        or not np.isfinite(np.r_[center, normal, world_origin, local_origin,
                                                 recorded_rotation.ravel()]).all()
                        or not np.allclose(recorded_rotation, rotation, rtol=0, atol=1e-12)
                        or not isinstance(registration.get('provenance'), str) or not registration['provenance']):
                    raise ValueError('invalid_native_frame_registration')
            horizontal_normal_squared = float(normal[:2] @ normal[:2])
            if (not np.isclose(np.linalg.norm(normal), 1., rtol=0, atol=1e-6)
                    or horizontal_normal_squared <= 1e-12):
                raise ValueError('invalid_visual_target_plane')
            if native is not None:
                expected_center = local_origin + rotation @ (center-world_origin)
                expected_normal = rotation @ normal
                if (not np.allclose(local_center, expected_center, rtol=0, atol=1e-6)
                        or not np.allclose(local_normal, expected_normal, rtol=0, atol=1e-6)):
                    result.update(status='FAIL', reason='target_map_registration_mismatch')
                    return result
            # Stand-off is signed normal distance from the original marker
            # plane, intersected with the unchanged hover-height plane.
            offset = (distance-normal[2]*(hover_z-center[2])) / horizontal_normal_squared
            standoff = np.r_[center[:2]+offset*normal[:2], hover_z]
            result['visual_standoff'] = dict(goal_world_nwu_m=standoff.tolist(),
                signed_plane_distance_m=float(normal @ (standoff-center)))
            endpoint_goals = [('ACQUIRE', 'HOLD', initial[:2]),
                              ('RETREAT', 'OBSERVE', standoff[:2]),
                              ('LAND', 'SETTLE', initial[:2])]
        if reference is not None:
            delta, motion_s, hold_s, tolerance = reference_endpoint(reference)
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
            goal = np.r_[initial[:2], hover_z] + rotation @ delta
            if abs(goal[2] - hover_z) > 1e-9:
                raise ValueError('reference_endpoint_changes_hover_height')
            endpoint_goals = [('RATE_HANDOVER' if reference_handover else 'REFERENCE', 'HOLD', initial[:2]),
                              ('LAND', 'SETTLE', goal[:2])]
            entered = decisions[starts[required.index('REFERENCE')]]
            settled = decisions[starts[required.index('SETTLE')]]
            start, end = entered + motion_s, settled
            if end-start + 1e-9 < hold_s or wall[0] > start or wall[-1] < end:
                raise ValueError('incomplete_reference_hold_coverage')
            indices = np.flatnonzero((wall >= start) & (wall <= end))
            if len(indices) < 2:
                raise ValueError('insufficient_reference_hold_samples')
            duration = float(np.interp(end, wall, physical) - np.interp(start, wall, physical))
            error = float(np.linalg.norm(p[indices] - goal, axis=1).max())
            result['reference_terminal_hold'] = dict(
                scope='sampled terminal hold from saved polynomial endpoint; not full-curve tracking or continuous clearance',
                expected_trace_sha256=reference['expected_trace_sha256'], goal_world_nwu_m=goal.tolist(),
                position_tolerance_m=tolerance, max_position_error_m=error, samples=len(indices),
                window_start_monotonic_s=start, window_end_monotonic_s=end,
                wall_duration_s=end-start, physical_duration_s=duration,
                passed=bool(error <= tolerance and duration + 1e-9 >= hold_s))
        for phase, hold_phase, goal in endpoint_goals:
            event = next(r for r in trace if r['phase'] == phase)
            end = event['evaluated_monotonic_s']
            start = event['settle_started_monotonic_s']
            hold_entered = max(r['evaluated_monotonic_s'] for i, r in enumerate(trace)
                              if r['phase'] == hold_phase and r['evaluated_monotonic_s'] <= end
                              and (i == 0 or trace[i-1]['phase'] != hold_phase))
            if (type(start) not in (int, float) or not np.isfinite(start) or start < hold_entered
                    or end-start + 1e-9 < config['settle_s']):
                raise ValueError('invalid_recorded_settle_interval:' + phase)
            right = int(np.searchsorted(wall, end))
            if right >= len(wall) or wall[right]-end > .1:
                raise ValueError('missing_settle_endpoint:' + phase)
            left = int(np.searchsorted(wall, start, side='right'))-1
            if left < 0 or start-wall[left] > .1:
                raise ValueError('incomplete_settle_truth:' + phase)
            # Bracketing points prove coverage only. Do not score a state from
            # before/after the decision window. Interpolate the CLOCK mapping,
            # not vehicle state; this remains a sampled-state assessment.
            indices = np.flatnonzero((wall >= start) & (wall <= end))
            if len(indices) < 2:
                raise ValueError('insufficient_settle_samples:' + phase)
            physical_duration = float(np.interp(end, wall, physical)-np.interp(start, wall, physical))
            expected_yaw = event['yaw_setpoint_rad'] if visual else yaw
            if not np.isfinite(expected_yaw):
                raise ValueError('invalid_recorded_yaw:' + phase)
            yaw_error = np.abs(np.arctan2(np.sin(native_yaw+expected_yaw), np.cos(native_yaw+expected_yaw)))
            metrics = dict(horizontal_error_m=float(np.linalg.norm(p[indices, :2]-goal, axis=1).max()),
                           height_error_m=float(abs(p[indices, 2]-hover_z).max()),
                           speed_m_s=float(np.linalg.norm(v[indices], axis=1).max()),
                           yaw_error_deg=float(np.rad2deg(yaw_error[indices]).max()), samples=len(indices),
                           window_start_monotonic_s=start, window_end_monotonic_s=end,
                           window_source='recorded stable_since to recorded transition decision',
                           wall_duration_s=float(end-start), physical_duration_s=physical_duration)
            metrics['passed'] = (metrics['horizontal_error_m'] <= config['position_tolerance_m'] and
                                 metrics['height_error_m'] <= config['height_tolerance_m'] and
                                 metrics['speed_m_s'] <= config['speed_tolerance_m_s'] and
                                 metrics['yaw_error_deg'] <= config['yaw_tolerance_deg'] and
                                 min(metrics['wall_duration_s'], metrics['physical_duration_s']) + 1e-9 >= config['settle_s'])
            result['endpoints'][phase] = metrics
        final = relevant[-1]['state']
        complete_stamp = decisions[starts[-1]]
        last = int(np.argmin(abs(wall-complete_stamp)))
        if abs(wall[last]-complete_stamp) > .1:
            raise ValueError('missing_complete_truth')
        landing = rows[last]
        if type(landing.get('ground_contact')) is not bool or 'ground_contact_force_n' not in landing:
            raise ValueError('missing_sampled_landing_contact')
        force = float(landing['ground_contact_force_n'])
        if not np.isfinite(force) or force < 0:
            raise ValueError('invalid_ground_contact_force')
        result['landing'] = dict(scope='sampled ground contact at COMPLETE, not continuous clearance',
            ground_contact=landing['ground_contact'], ground_contact_force_n=force,
            height_error_m=float(abs(p[last, 2]-(ground_z+config['initial_reference_height_m']))),
            speed_m_s=float(np.linalg.norm(v[last])))
        result['landing']['passed'] = bool(final['landed'] and not final['armed'] and landing['ground_contact'] and force > 0
            and result['landing']['height_error_m'] <= config['height_tolerance_m']
            and result['landing']['speed_m_s'] <= config['speed_tolerance_m_s'])
        result['passed'] = all(item['passed'] for item in result['endpoints'].values()) and result['landing']['passed']
        if reference is not None:
            result['passed'] &= result['reference_terminal_hold']['passed']
        result['status'] = 'PASS' if result['passed'] else 'FAIL'
    except (KeyError, TypeError, ValueError, IndexError, OSError, EOFError) as error:
        result['reason'] = str(error)
    return result


def fusion_evidence(directory):
    """Require complete, continuously logged aiding flags for each armed window."""
    from pyulog import ULog
    import struct
    files = sorted(Path(directory).glob('log/**/*.ulg'))
    result = dict(passed=False, status='BLOCKED', files=[], armed_windows=[])
    fields = ('cs_opt_flow', 'cs_rng_hgt', 'cs_gnss_pos', 'cs_gnss_vel', 'cs_gps_hgt',
              'cs_gnss_yaw', 'cs_ev_pos', 'cs_ev_vel', 'cs_ev_hgt', 'cs_ev_yaw')
    try:
        if not files:
            raise ValueError('missing_ulog')
        for path in files:
            ulog = ULog(str(path), message_name_filter_list=['estimator_status_flags', 'vehicle_status'])
            result['files'].append(dict(path=str(path), sha256=sha(path), corruption=bool(ulog.file_corruption),
                                       dropouts=len(ulog.dropouts)))
            if ulog.file_corruption:
                raise ValueError('corrupted_ulog')
            state = ulog.get_dataset('vehicle_status').data
            flags = ulog.get_dataset('estimator_status_flags').data
            st = np.asarray(state['timestamp'], float)*1e-6
            ft = np.asarray(flags['timestamp'], float)*1e-6
            for name, stamps in (('vehicle_status', st), ('estimator_status_flags', ft)):
                if len(stamps) < 2 or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
                    raise ValueError('invalid_ulog_clock:' + name)
            for field in fields:
                if field not in flags or np.asarray(flags[field]).shape != ft.shape:
                    raise ValueError('missing_or_invalid_fusion_field:' + field)
            armed = np.asarray(state['arming_state']) == 2
            if armed.shape != st.shape or armed[0] or armed[-1]:
                raise ValueError('incomplete_armed_window')
            edges = np.diff(armed.astype(int))
            for begin, end in zip(np.flatnonzero(edges == 1)+1, np.flatnonzero(edges == -1)+1):
                first, last = st[begin], st[end]
                lo = int(np.searchsorted(ft, first, side='right'))-1
                hi = int(np.searchsorted(ft, last))
                if (lo < 0 or hi >= len(ft) or np.max(np.diff(ft[lo:hi+1])) > 1.1
                        or np.max(np.diff(st[max(0, begin-1):end+1])) > 1.1):
                    raise ValueError('incomplete_armed_fusion_coverage')
                if any(first-1.1 <= drop.timestamp*1e-6 <= last for drop in ulog.dropouts):
                    raise ValueError('logger_dropout_in_armed_window')
                # Rows are periodic state observations plus state changes. Hold
                # the last value across their recorded interval, not an any().
                active = slice(lo, hi if ft[hi] >= last else hi+1)
                if any(not np.isin(np.asarray(flags[f])[active], [0, 1]).all() for f in fields):
                    raise ValueError('invalid_fusion_flag_value')
                window = dict(path=str(path), start_s=float(first), end_s=float(last),
                    flow=bool(np.all(flags['cs_opt_flow'][active])),
                    range_height=bool(np.all(flags['cs_rng_hgt'][active])),
                    gps=any(bool(np.any(flags[f][active])) for f in fields[2:6]),
                    external_vision=any(bool(np.any(flags[f][active])) for f in fields[6:]))
                window['passed'] = window['flow'] and window['range_height'] and not window['gps'] and not window['external_vision']
                result['armed_windows'].append(window)
        if not result['armed_windows']:
            raise ValueError('no_complete_armed_window')
        result['passed'] = all(window['passed'] for window in result['armed_windows'])
        result['status'] = 'PASS' if result['passed'] else 'FAIL'
    except (KeyError, TypeError, ValueError, IndexError, OSError, struct.error) as error:
        result['reason'] = str(error)
    return result


class Aircraft:
    """Bridge the unchanged registered actuators to the existing PX4 HIL API."""
    def __init__(self, registry_path, output, *, visual=False, scene='flat', marker_light=False):
        if scene not in ('flat', 'native') or marker_light and (scene != 'native' or not visual):
            raise ValueError('Lamp-on requires a visual mission in the native scene')
        registry_path = Path(registry_path).resolve()
        registry = json.loads(registry_path.read_text())
        entry = registry['entries']['default']
        source = registry_path.parent / entry['path']
        metadata_path = registry_path.parent / registry['plant_metadata']
        provenance_path = registry_path.parent / registry['provenance']
        provenance = json.loads(provenance_path.read_text())
        if (registry['aircraft'], registry['release'], registry['mujoco_proxy'], registry['mass_kg']) != ('ASM2', '1.0.0', '0.1.0', .142):
            raise ValueError('Requires registered ASM2 1.0.0 / 142 g')
        if sha(source) != entry['sha256'] or mujoco.__version__ != registry['mujoco_version']:
            raise ValueError('Aircraft or MuJoCo identity mismatch')
        if provenance['payload_sha256'] != registry['archive_payload_sha256']:
            raise ValueError('Aircraft provenance identity mismatch')
        root = expanded_root(source)
        inputs = {str(p): sha(p) for p in (registry_path, source, metadata_path, provenance_path)}
        for path in [source, metadata_path, *[Path(a.attrib['file']) for a in root.findall('asset/*') if 'file' in a.attrib]]:
            key = path.relative_to(provenance_path.parent).as_posix()
            if sha(path) != provenance['files'].get(key):
                raise ValueError(f'Aircraft payload mismatch: {key}')
            inputs[str(path)] = sha(path)
        metadata = json.loads(metadata_path.read_text())
        world = root.find('worldbody')
        body = world.find('body')
        body.set('pos', '0 0 0')
        self.name = body.get('name')
        native_info = None
        if scene == 'native':
            from rm27_sim.integration import native_scene
            inputs[str(Path(native_scene.__file__).resolve())] = sha(native_scene.__file__)
            root, native_info = native_scene.compose_native_scene(root)
            world = root.find('worldbody')
            body = next(b for b in world.iter('body') if b.get('name') == self.name)
        joint = body.find('freejoint')
        if joint is None:
            raise ValueError('Registered aircraft requires a free joint')
        joint.set('name', 'asm2_free')
        self.visual_scene = None
        if visual:
            from .visual_sensor import compose_scene
            self.visual_scene = compose_scene(root, body, landmark=native_info['landmark'] if native_info else None)
            if marker_light:
                self.visual_scene['marker_light'] = dict(geom_name=native_info['landmark']['name'], emission=1.)
        # Use the existing 1 ms free-flight profile for real-time HIL, not the
        # 0.1 ms contact profile. Preserve aircraft colliders and actuator dynamics.
        root.find('option').set('timestep', str(metadata['free_flight_dt_s']))
        if scene == 'flat':
            ET.SubElement(world, 'geom', name='first_flight_ground', type='plane', size='10 10 .1',
                          contype='1', conaffinity='1', friction='.8 .005 .0001')
        xml = output / 'scene.xml'
        ET.ElementTree(root).write(xml, encoding='unicode')
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.body = self.model.body(self.name).id
        aircraft_joint = self.model.joint('asm2_free').id
        self.qadr = int(self.model.jnt_qposadr[aircraft_joint])
        self.dadr = int(self.model.jnt_dofadr[aircraft_joint])
        self.carriage_qadr = (int(self.model.jnt_qposadr[self.model.joint(native_info['carriage']['joint']).id])
                              if native_info else None)
        self.motors = np.array([self.model.actuator(f'motor_{i}').id for i in range(4)])
        self.maximum = self.model.actuator_ctrlrange[self.motors, 1].copy()
        colliders = ((self.model.geom_bodyid == self.body) &
                     (self.model.geom_contype | self.model.geom_conaffinity).astype(bool))
        if (not np.isclose(self.model.body_mass[self.body], .142) or
                self.model.jnt_type[aircraft_joint] != mujoco.mjtJoint.mjJNT_FREE or
                np.count_nonzero(colliders) != entry['collision_geoms']):
            raise ValueError('Compiled aircraft identity mismatch')
        from rm27_sim.experiments.asm2_recovery_fixture import _minimum_projection
        self.ground_height = -_minimum_projection(self.model, self.body, np.array([0., 0., 1.]))
        self.ground_z = 0.
        self.ground_ids = {self.model.geom('first_flight_ground').id} if scene == 'flat' else set()
        takeoff_xy = [0., 0.]
        if native_info:
            mujoco.mj_forward(self.model, self.data)
            support = native_scene.ground_reference(self.model, self.data, native_info)
            native_info.update(support)
            native_info['target_world'] = native_info['landmark']
            self.ground_z = support['ground_z_m']
            self.ground_ids = set(support['landing_geom_ids'])
            takeoff_xy = native_info['takeoff_xy_m']
        self.takeoff_world = np.array([*takeoff_xy, self.ground_z + self.ground_height])
        self.data.qpos[self.qadr:self.qadr+3] = self.takeoff_world + [0., 0., .001]
        mujoco.mj_forward(self.model, self.data)
        for contact in self.data.contact:
            if self.body in self.model.geom_bodyid[contact.geom] and contact.dist < -1e-6:
                names = [self.model.geom(int(g)).name for g in contact.geom]
                raise ValueError(f'Aircraft starts in collision: {names}, distance={contact.dist}')
        self.identity = dict(registry=registry, source_sha256=inputs, scene_sha256=sha(xml),
                             parameters=metadata['provenance'], ground_height_m=self.ground_height,
                             physics_profile='registered-free-flight-dt; not contact-dt equivalence',
                             physics_dt_s=self.model.opt.timestep, mujoco=mujoco.__version__)
        if native_info:
            self.identity['native_scene'] = native_info
        if self.visual_scene:
            self.identity['visual_scene'] = self.visual_scene
        save(output / 'model.json', self.identity)

    def step_normalized(self, controls):
        self.step_normalized_batch(controls, 1)

    def step_normalized_batch(self, controls, steps):
        """Hold one command for native steps; publish derived state at the end.

        This endpoint-only API is for the current sensor/plugin/callback-free
        Aircraft model. Intermediate contact/sensor observers use single steps.
        Each mj_step retains the model's integrator, timestep and checks.
        """
        if type(steps) is not int or steps <= 0:
            raise ValueError('Native step count must be a positive integer')
        controls = np.asarray(controls, float)
        if controls.shape != (4,) or not np.isfinite(controls).all() or np.any((controls < 0) | (controls > 1)):
            raise ValueError('Invalid normalized rotor command')
        self.data.ctrl[self.motors] = controls * self.maximum
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def state(self):
        q, v = self.data.qpos[self.qadr:self.qadr+7], self.data.qvel[self.dadr:self.dadr+6]
        return dict(timestamp=float(self.data.time), position=to_ap(q[:3]).tolist(),
                    velocity=to_ap(v[:3]).tolist(),
                    quaternion=attitude_to_ap(q[3:7]).tolist(),
                    imu=dict(gyro=to_ap(v[3:6]).tolist(),
                             accel_body=specific_force(self.data.xmat[self.body].reshape(3, 3),
                                                       self.data.qacc[self.dadr:self.dadr+3]).tolist()))

    def truth(self):
        contact_force = 0.
        wrench = np.zeros(6)
        for index in range(self.data.ncon):
            a, b = self.data.contact[index].geom
            if ((a in self.ground_ids and self.model.geom_bodyid[b] == self.body) or
                    (b in self.ground_ids and self.model.geom_bodyid[a] == self.body)):
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                contact_force += max(0., float(wrench[0]))
        q, v = self.data.qpos[self.qadr:self.qadr+7], self.data.qvel[self.dadr:self.dadr+6]
        result = dict(position_nwu=q[:3].tolist(), velocity_nwu=v[:3].tolist(),
                    quaternion_flu_to_nwu=q[3:7].tolist(),
                    body_rates_flu=v[3:6].tolist(),
                    ground_contact=contact_force > 0., ground_contact_force_n=contact_force,
                    actual_thrust_n=self.data.actuator_force[self.motors].tolist())
        if self.carriage_qadr is not None:
            result['native_carriage_position_m'] = float(self.data.qpos[self.carriage_qadr])
        return result


def register_native_map(plant, telemetry, config):
    """Freeze a surveyed simulation takeoff datum before the mission is started."""
    native = plant.identity.get('native_scene')
    if native is None:
        return
    now = float(plant.data.time)
    for key, ttl in (('local_time', .1), ('attitude_time', .1), ('heartbeat_time', .5)):
        if not 0 <= now - telemetry.get(key, -10.) <= ttl:
            raise ValueError('Native map registration needs fresh disarmed PX4 state')
    if telemetry.get('armed') is not False:
        raise ValueError('Native map registration requires disarmed PX4')
    local = np.asarray(telemetry.get('local_position'), float)
    q = np.asarray(telemetry.get('quaternion'), float)
    if local.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[local, q]).all():
        raise ValueError('Invalid native map registration state')
    yaw = np.arctan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
    if abs(yaw) > np.deg2rad(2.):
        raise ValueError('Native fixture requires its declared aligned initial yaw axes')
    rotation = np.diag([1., -1., -1.])
    native['frame_registration'] = dict(world_reference_nwu_m=plant.takeoff_world.tolist(),
        local_reference_ned_m=local.tolist(), rotation_nwu_to_ned=rotation.tolist(),
        px4_estimated_yaw_rad=float(yaw), simulation_time_s=now,
        provenance='declared zero-yaw takeoff COM + fresh disarmed PX4 local origin; frozen before mission; no in-flight truth feedback')
    if 'visual' in config:
        target = native['target_world']
        config['visual']['target_map'].update(
            position_ned_m=(local + rotation @ (np.asarray(target['position_nwu_m'])-plant.takeoff_world)).tolist(),
            front_normal_ned=(rotation @ np.asarray(target['front_normal_nwu'])).tolist())


def run(args):
    from rm27_px4_sitl.runtime import Runtime
    from pymavlink.dialects.v20 import common as mav
    endpoint = mission_endpoint(args)
    visual = getattr(args, 'visual_detector', None) is not None
    if visual != (getattr(args, 'vision_config', None) is not None):
        raise ValueError('Visual mission requires both detector executable and detector configuration')
    if visual and endpoint['mission_clock'] != 'shared_host_monotonic':
        raise ValueError('Visual capture currently requires the same host monotonic clock')
    profile = getattr(args, 'profile', 'flow')
    if profile not in ('flow', 'mtf', 'flow_no_mag', 'mtf_no_mag'):
        raise ValueError('Unsupported first-flight sensor profile')
    max_wall_s = getattr(args, 'max_wall_s', 240.)
    if type(max_wall_s) not in (int, float) or not np.isfinite(max_wall_s) or not 20 <= max_wall_s <= 600:
        raise ValueError('Fixture wall timeout must be in [20,600] seconds')
    output, mission, config_path = (Path(p).resolve() for p in (args.output, args.mission, args.config))
    output.mkdir(parents=True, exist_ok=False)
    plant = Aircraft(args.aircraft, output, visual=visual, scene=getattr(args, 'scene', 'flat'),
                     marker_light=getattr(args, 'marker_light', False))
    px4_output = output / 'px4'
    px4_output.mkdir()
    config = json.loads(config_path.read_text())
    if set(config) - {'admission', 'reference', 'rate_response'} != {'schema_version', 'execution_enabled', 'link', 'mission'}:
        raise ValueError('Unexpected mission configuration')
    reference = config.get('reference')
    rate_response = config.get('rate_response')
    if sum((visual, reference is not None, rate_response is not None)) > 1:
        raise ValueError('Only one mission route extension may be selected')
    if reference is not None:
        if visual or mission.name != 'reference_mission.py':
            raise ValueError('Reference fixture requires reference_mission.py and no visual route')
        reference_endpoint(reference)
    if rate_response is not None and mission.name != 'rate_response_mission.py':
        raise ValueError('Rate response fixture requires rate_response_mission.py')
    if rate_response is not None:
        registry_path = Path(args.aircraft).resolve()
        metadata_path = registry_path.parent / plant.identity['registry']['plant_metadata']
        if (Path(rate_response['aircraft_registry']).resolve() != registry_path or
                rate_response['aircraft_registry_sha256'] != sha(registry_path) or
                rate_response['plant_metadata_sha256'] != sha(metadata_path)):
            raise ValueError('Rate response model does not match the simulated aircraft')
    config['execution_enabled'] = True
    config['mission'].update(initial_reference_height_m=plant.ground_height, min_battery_voltage_v=7.)
    # Expected firmware identity is read from the pinned build, not learned from
    # the peer. PX4 overlays three vendor-version bytes on the little-endian hash.
    commit = subprocess.check_output(['git', '-C', str(args.firmware), 'rev-parse', 'HEAD'], text=True).strip()
    firmware = dict(flight_sw_version=17891583, flight_custom_version_hex=(int(commit[:16], 16) &
                    0xFFFFFFFFFF000000).to_bytes(8, 'little').hex(), vendor_id=0, product_id=0)
    rate_adapter_binding = None
    if reference is not None:
        rate_adapter_binding = rate_adapter_fixture_identity(reference.get('rate_adapter'), config['mission'],
            firmware=args.firmware, firmware_commit=commit, aircraft=args.aircraft, plant_identity=plant.identity)
    source_names = ('first_flight.py', 'first_flight_mavlink.py', 'first_flight_identity.py', 'telemetry.py')
    if reference is not None:
        source_names += ('reference_mission.py', 'reference_tracking.py', 'timesync.py',
                         'runtime_adapters.py', 'runtime_contracts.py')
    if rate_response is not None:
        source_names += ('rate_response_mission.py',)
    if visual:
        if mission.name != 'visual_mission.py':
            raise ValueError('Visual fixture requires the visual_mission.py entry point')
        source_names += ('visual_mission.py',)
        visual_port = 20000 + 2 * args.instance
        config['visual'] = dict(
            target_map=dict(position_ned_m=[3., 0., -1.], front_normal_ned=[-1., 0., 0.], stand_off_m=1.),
            input=dict(bind=['127.0.0.1', visual_port+1], peer=['127.0.0.1', visual_port],
                       source_id=f'ASM2-camera-{uuid.uuid4().hex}', epoch=0,
                       clock_domain='linux_monotonic',
                       clock_epoch=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))
    admitted_mission = ({'mission': config['mission'], 'rate_response': rate_response} if rate_response is not None else
                        {'mission': config['mission'], 'reference': reference} if reference is not None else
                        dict(mission=config['mission'], visual=config['visual']) if visual else config['mission'])
    config['admission'] = dict(profile_id=f'SITL-ASM2-{profile}-{uuid.uuid4().hex[:12]}', firmware=firmware,
        parameters={'EKF2_GPS_CTRL': {'type': 6, 'value': 0}, 'EKF2_EV_CTRL': {'type': 6, 'value': 0},
                    'EKF2_OF_CTRL': {'type': 6, 'value': 1}, 'EKF2_RNG_CTRL': {'type': 6, 'value': 2},
                    'COM_RC_IN_MODE': {'type': 6, 'value': 0}},
        source_sha256={name: sha(mission.with_name(name)) for name in source_names},
        mission_sha256=hashlib.sha256(json.dumps(admitted_mission, sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode()).hexdigest(), timeout_s=5.)
    child = None
    sensor = None
    actuator_recording = None
    result = dict(passed=False, scope='PC PX4 + numerical flow/range; no hardware qualification',
                  source_sha256=sha(__file__), profile=profile, truth_used_for_control=False,
                  execution=endpoint, max_wall_s=max_wall_s,
                  firmware_commit=commit, native_sensor_calibration='UNVERIFIED',
                  binary_sha256=sha(args.firmware/'build/px4_sitl_default/bin/px4'),
                  parameter_metadata_sha256=sha(args.firmware/'build/px4_sitl_default/parameters.json'))
    if rate_adapter_binding is not None:
        result['rate_adapter_binding'] = rate_adapter_binding
    started = time.monotonic()
    try:
        with ExitStack() as visual_resources, (output / 'actuator_commands.jsonl').open('x') as actuators, \
                Runtime(plant, px4_output, instance=args.instance, source=args.firmware, profile=profile,
                        actuator_recorder=lambda record: actuator_recording(record)) as runtime, \
                ThreadPoolExecutor(max_workers=1) as setup_worker, \
                (output / 'truth.jsonl').open('x') as truth, (output / 'mission.log').open('x') as mission_log:
            result['sensor_configuration'] = runtime.sensor_configuration
            result['parameter_profile'] = runtime.parameter_profile
            if visual:
                from .visual_sensor import VisualSensor
                observation_input = config['visual']['input']
                sensor = visual_resources.enter_context(VisualSensor(
                    plant, output/'visual', args.visual_detector, args.vision_config,
                    bind=observation_input['peer'], peer=observation_input['bind'],
                    source_id=observation_input['source_id'], clock_epoch=observation_input['clock_epoch'],
                    marker_light=plant.visual_scene.get('marker_light')))
            metadata = json.loads((args.firmware/'build/px4_sitl_default/parameters.json').read_text())
            types = {p['name']: p['type'] for p in metadata['parameters']}
            # Model/allocation, gains, aiding, and failure actions have explicit
            # reviewed expectations. This is a subset, not full FC attestation.
            names = [k for k in runtime.expected if k.startswith(('CA_', 'PWM_MAIN_', 'MC_'))]
            names += ['SYS_HAS_MAG', 'EKF2_MAG_TYPE', 'SENS_FLOW_MINHGT',
                      'EKF2_GPS_CTRL', 'EKF2_EV_CTRL', 'EKF2_OF_CTRL', 'EKF2_RNG_CTRL', 'EKF2_HGT_REF',
                      'MPC_THR_HOVER', 'COM_OF_LOSS_T', 'COM_OBL_RC_ACT', 'THR_MDL_FAC']
            config['admission']['parameters'] = {k: dict(type=6 if types[k]=='Int32' else 9,
                       value=int(runtime.expected[k]) if types[k]=='Int32' else float(runtime.expected[k])) for k in names}
            config['admission']['parameters']['COM_RC_IN_MODE'] = dict(type=6, value=0)
            # EKF2_MIN_RNG is the expected reading at rest, NOT the sensor's
            # minimum measurement distance. Match this aircraft's COM-mounted
            # synthetic range finder and its MAVLink centimetre quantization.
            native = plant.identity.get('native_scene')
            range_at_rest = (plant.takeoff_world[2] - native['range_surface_z_m'] if native else plant.ground_height)
            ground_range = round(range_at_rest*100)/100
            config['admission']['parameters']['EKF2_MIN_RNG'] = dict(type=9, value=ground_range)
            if reference is not None:
                # Expectations are declared by the selected controller model;
                # they are read back by IdentityAdmission, never written here.
                for name, expected in reference['rate_adapter']['model_identity']['parameters'].items():
                    previous = config['admission']['parameters'].get(name)
                    if previous is not None and (previous['type'] != expected['type'] or
                            (np.float32(previous['value']) != np.float32(expected['value']) if expected['type'] == 9
                             else previous['value'] != expected['value'])):
                        raise ValueError('rate_adapter_parameter_expectation_conflict:' + name)
                    config['admission']['parameters'][name] = dict(expected)
            result['ground_range_configuration'] = dict(parameter='EKF2_MIN_RNG', value_m=ground_range,
                nominal_unquantized_range_m=range_at_rest,
                source='declared resting COM above original range surface, centimetre DISTANCE_SENSOR; simulation-only')
            from rm27_px4_sitl import runtime as runtime_module, flow, bridge
            result['backend_sources'] = {str(p): sha(p) for p in (Path(runtime_module.__file__),
                                        Path(flow.__file__), Path(bridge.__file__))}
            if reference is not None or rate_response is not None:
                from rm27_px4_sitl import control
                result['backend_sources'][str(Path(control.__file__))] = sha(control.__file__)
            actuator_recording = ActuatorRecording(actuators, runtime, motor_order=bridge.MOTOR_ORDER,
                max_wall_s=max_wall_s, provenance=dict(firmware_commit=commit,
                    binary_sha256=result['binary_sha256'], backend_sources=result['backend_sources'],
                    scene_sha256=plant.identity['scene_sha256'], model_sources=plant.identity['source_sha256']))
            # Add an independent mission telemetry socket. Existing Runtime owns
            # HIL and physics; the unchanged external mission observes only PX4.
            mission_port = endpoint['fixture_port']
            config['link'] = dict(bind=[endpoint['mission_host'], endpoint['mission_port']],
                                  peer=[endpoint['fixture_host'], mission_port],
                                  system=runtime.system, component=1)
            setup_done = False
            setup_future = None
            mission_finished_at = None
            mission_ready = seen_armed = False
            next_rc = next_sample = 0.
            sim_wall = time.monotonic()
            while time.monotonic() - started < max_wall_s:
                frame = runtime.step()
                sim_time = float(plant.data.time)
                runtime.receive()
                if sensor is not None:
                    sensor.step(runtime)
                if setup_future is None and sim_time >= 2:
                    # These parameters apply only to this owned simulator's RAM.
                    params = dict(COM_RC_IN_MODE=0, RC_MAP_ROLL=1, RC_MAP_PITCH=2,
                                  RC_MAP_THROTTLE=3, RC_MAP_YAW=4, RC_CHAN_CNT=4, EKF2_MIN_RNG=ground_range)
                    commands = [('param', 'set', k, str(v)) for k, v in params.items()]
                    commands += [('mavlink', 'start', '-u', str(mission_port), '-o', str(endpoint['mission_port']),
                                  '-t', endpoint['mission_host'], '-r', '30000', '-m', 'onboard')]
                    streams = dict(HEARTBEAT=5, LOCAL_POSITION_NED=20, ATTITUDE=20,
                                   ESTIMATOR_STATUS=5, EXTENDED_SYS_STATE=5, SYS_STATUS=2, RC_CHANNELS=10)
                    if reference is not None:
                        streams['ODOMETRY'] = config['mission']['rate_hz']
                    commands += [('mavlink', 'stream', '-u', str(mission_port), '-s', k, '-r', str(v))
                                 for k, v in streams.items()]
                    def setup_link():
                        with (output / 'setup.log').open('x') as setup:
                            for module, *values in commands:
                                subprocess.run([str(runtime.binary.parent / ('px4-'+module)), '--instance',
                                                str(args.instance), *values], check=True, timeout=10, stdout=setup, stderr=setup)
                        with (output/'parameters.txt').open('x') as parameters:
                            subprocess.run([str(runtime.binary.parent/'px4-param'), '--instance', str(args.instance),
                                            'show', '-a'], check=True, timeout=10, stdout=parameters, stderr=parameters)
                    setup_future = setup_worker.submit(setup_link)
                if not setup_done and setup_future is not None and setup_future.done():
                    setup_future.result()
                    setup_done = True
                if setup_done and sim_time >= next_rc:
                    runtime.mav.rc_channels_override_send(runtime.system, 1, 1500, 1500, 1000, 1500,
                                                          65535, 65535, 65535, 65535)
                    runtime.mav.heartbeat_send(6, 8, 0, 0, 4)
                    next_rc = sim_time + .05
                if setup_done and sim_time >= 12 and not mission_ready:
                    register_native_map(plant, runtime.telemetry, config)
                    admitted_mission = ({'mission': config['mission'], 'rate_response': rate_response} if rate_response is not None else
                                        {'mission': config['mission'], 'reference': reference} if reference is not None else
                                        dict(mission=config['mission'], visual=config['visual']) if visual else config['mission'])
                    config['admission']['mission_sha256'] = hashlib.sha256(json.dumps(admitted_mission,
                        sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
                    save(output / 'model.json', plant.identity)
                    runtime.command(mav.MAV_CMD_DO_SET_MODE, 1, 3, 0)  # simulated POSCTL before mission preflight
                    save(output / 'mission-config.json', config)
                    mission_ready = True
                    command = [sys.executable, str(mission), 'run', '--config', str(output/'mission-config.json'),
                               '--execute', '--output', str(output/'mission')]
                    print(json.dumps(dict(event='mission_ready', config=str(output/'mission-config.json'),
                                          execution=endpoint)), flush=True)
                    if endpoint['mode'] == 'local_child':
                        child = subprocess.Popen(command, stdout=mission_log, stderr=subprocess.STDOUT,
                                                 env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
                        result['mission_command'] = command
                if sim_time >= next_sample:
                    truth.write(json.dumps(dict(wall_monotonic_s=time.monotonic(), **frame))+'\n')
                    next_sample = sim_time + .05
                if endpoint['mode'] == 'external' and mission_ready:
                    seen_armed |= runtime.telemetry.get('armed') is True
                    finished = (seen_armed and runtime.telemetry.get('armed') is False
                                and runtime.telemetry.get('landed_state') == 1
                                and sim_time-runtime.telemetry.get('heartbeat_time', -10) < 1
                                and sim_time-runtime.telemetry.get('landed_time', -10) < 1)
                    if finished and mission_finished_at is None:
                        mission_finished_at = sim_time
                        result['observed_external_completion'] = 'landed_and_disarmed'
                elif child is not None and child.poll() is not None:
                    if mission_finished_at is None:
                        mission_finished_at = sim_time
                        result['mission_exit_code'] = child.returncode
                # Retain the 1 Hz estimator log tail after observed completion.
                if mission_finished_at is not None and sim_time-mission_finished_at >= 2.1:
                    break
                # Mission uses host monotonic time; physics is explicitly paced
                # at 1x. It never relabels simulation source time as host time.
                delay = sim_wall + sim_time - time.monotonic()
                if delay > 0:
                    time.sleep(min(delay, .004))
            else:
                result['failure'] = 'bounded_fixture_timeout'
    except Exception as error:
        result['failure'] = f'{type(error).__name__}: {error}'
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait(timeout=5)
        result['wall_s'] = time.monotonic() - started
        result['runner_unchanged'] = sha(__file__) == result['source_sha256']
        if sensor is not None:
            result['visual_sensor'] = sensor.summary
        if actuator_recording is not None:
            result['actuator_recording'] = actuator_recording.summary(
                output/'actuator_commands.jsonl', expected_end_sim_s=float(plant.data.time), failure=result.get('failure'))
        assess_output(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('aircraft', 'firmware', 'mission', 'config', 'output'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--instance', type=int, default=81)
    parser.add_argument('--profile', choices=('flow', 'mtf', 'flow_no_mag', 'mtf_no_mag'), default='flow')
    parser.add_argument('--external-mission', action='store_true',
                        help='Publish mission-config.json for a separately launched mission; do not launch a child')
    parser.add_argument('--fixture-host', default='127.0.0.1', help='PC IPv4 address reachable by the mission host')
    parser.add_argument('--mission-host', default='127.0.0.1', help='Explicit IPv4 address of the mission host')
    parser.add_argument('--max-wall-s', type=float, default=240., help='Bounded fixture lifetime, including remote startup')
    parser.add_argument('--assess-output', type=Path,
                        help='After copying external mission results into RUN/mission, assess the existing RUN')
    parser.add_argument('--visual-detector', type=Path, help='Native RGB detector for the complete noncontact visual route')
    parser.add_argument('--vision-config', type=Path, help='Reviewed simulation detector configuration')
    parser.add_argument('--scene', choices=('flat', 'native'), default='flat',
                        help='Flat diagnostic fixture or original native terrain and target geometry')
    parser.add_argument('--marker-light', action='store_true',
                        help='Explicit synthetic lamp-on rendering of the original native lens; geometry unchanged')
    parser.add_argument('--report-script', type=Path, help='Standalone offline report generator, run after evidence is saved')
    args = parser.parse_args()
    if args.assess_output:
        result = assess_output(args.assess_output)
    else:
        missing = [name for name in ('aircraft', 'firmware', 'mission', 'config', 'output') if getattr(args, name) is None]
        if missing:
            parser.error('run requires ' + ', '.join('--'+name for name in missing))
        result = run(args)
    if args.report_script:
        output = args.assess_output or args.output
        try:
            subprocess.run([sys.executable, str(args.report_script.resolve()), str(output.resolve())],
                           capture_output=True, text=True, timeout=20, check=True)
            result['report'] = dict(status='PASS', path=str(output/'report.html'),
                                   source_sha256=sha(args.report_script))
        except (OSError, subprocess.SubprocessError) as error:
            result['report'] = dict(status='FAIL', reason=str(error))
        save(output/'summary.json', result)
    print(json.dumps({key: value for key, value in result.items() if key != 'mission'}, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
