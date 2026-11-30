"""Offline evidence checks; no PX4 launch or MuJoCo stepping."""
import gzip
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rm27_sim.autopilot.first_flight import (
    ActuatorRecording, assess_output, assess_recording, fusion_evidence, mission_endpoint, rate_adapter_fixture_identity,
    register_native_map,
)


def actuator_recording(stream, *, max_wall_s=1.):
    # Deliberately no data.act or physics truth API: the journal only observes
    # commands, compiled mapping and the initially declared simulation clock.
    model = SimpleNamespace(opt=SimpleNamespace(timestep=.001),
        actuator=lambda index: SimpleNamespace(name=f'motor_{index}'),
        actuator_dyntype=np.full(4, 3), actuator_dynprm=np.full((4, 10), .04))
    plant = SimpleNamespace(data=SimpleNamespace(time=0.), model=model,
                            motors=np.array([3, 0, 2, 1]), maximum=np.array([2., 4., 6., 8.]))
    runtime = SimpleNamespace(plant=plant, control_period=.004)
    return ActuatorRecording(stream, runtime, motor_order=[0, 1, 2, 3],
                             provenance={'firmware_commit': 'a'*40}, max_wall_s=max_wall_s)


def actuator_application(index, *, start=None):
    return dict(application_index=index, source_kind='STARTUP_ZERO' if index == 0 else 'HIL_ACTUATOR_CONTROLS',
        source_time_usec=None if index == 0 else 1_000_000+4_000*index,
        controls_normalized=[0.]*4 if index == 0 else [.1, .2, .3, .4],
        apply_start_sim_s=index*.004 if start is None else start, apply_end_sim_s=(index+1)*.004,
        host_apply_start_monotonic_s=50.+index*.004, host_apply_end_monotonic_s=50.+index*.004+.0001)


def test_motor_journal_retains_each_applied_interval_and_declared_mapping_without_truth(tmp_path):
    journal = tmp_path/'actuator_commands.jsonl'
    commands = [actuator_application(index) for index in range(3)]
    with journal.open('x') as stream:
        recorder = actuator_recording(stream)
        for command in commands:
            recorder(command)
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(rows) == 4  # Equal consecutive motor values are still distinct applications.
    assert rows[0]['initial_activation']['measured'] is False
    assert rows[0]['initial_activation']['values_N'] == [0.]*4
    assert [c['actuator_id'] for c in rows[0]['mapping']['channels']] == [3, 0, 2, 1]
    assert [c['force_target_scale_N'] for c in rows[0]['mapping']['channels']] == [2., 4., 6., 8.]
    assert [c['hil_control_index'] for c in rows[0]['mapping']['channels']] == [0, 1, 2, 3]
    assert [dict(record_type='application', **c) for c in commands] == rows[1:]
    summary = recorder.summary(journal, expected_end_sim_s=.012, failure=None)
    assert summary['status'] == 'PASS' and summary['complete']
    assert summary['startup_zero_records'] == 1 and summary['hil_records'] == 2
    assert summary['bytes'] == summary['persisted_bytes'] == journal.stat().st_size
    assert summary['sha256'] == summary['persisted_sha256'] == hashlib.sha256(journal.read_bytes()).hexdigest()
    assert recorder.summary(journal, expected_end_sim_s=.016, failure=None)['status'] == 'FAIL'
    assert recorder.summary(journal, expected_end_sim_s=.012, failure='flush_failed')['status'] == 'FAIL'


def test_motor_journal_detects_prefix_removal_and_same_size_corruption_before_finalization(tmp_path):
    journal = tmp_path/'actuator_commands.jsonl'
    with journal.open('x') as stream:
        recorder = actuator_recording(stream)
        for index in range(3):
            recorder(actuator_application(index))
    emitted = journal.read_bytes()
    lines = emitted.splitlines(keepends=True)
    missing_startup = b''.join(lines[:1]+lines[2:])
    changed_control = emitted.replace(b'"controls_normalized":[0.1', b'"controls_normalized":[0.9', 1)
    assert len(changed_control) == len(emitted) and changed_control != emitted
    for corrupted in (missing_startup, changed_control):
        journal.write_bytes(corrupted)
        result = recorder.summary(journal, expected_end_sim_s=.012, failure=None)
        assert result['status'] == 'FAIL' and not result['complete']
        assert result['records'] == 3  # In-memory completeness cannot bless disk corruption.
        assert result['sha256'] == hashlib.sha256(emitted).hexdigest()
        assert result['bytes'] == len(emitted)
        assert result['persisted_sha256'] == hashlib.sha256(corrupted).hexdigest()
        assert result['persisted_bytes'] == len(corrupted)


@pytest.mark.parametrize('defect', ['gap', 'order', 'budget'])
def test_motor_journal_rejects_incomplete_prefix_and_exceeded_budget(defect):
    stream = io.StringIO()
    recorder = actuator_recording(stream, max_wall_s=.004)
    recorder(actuator_application(0))
    before = stream.getvalue()
    if defect == 'gap':
        with pytest.raises(ValueError, match='incomplete or unordered'):
            recorder(actuator_application(1, start=.005))
    elif defect == 'order':
        with pytest.raises(ValueError, match='incomplete or unordered'):
            recorder(actuator_application(2, start=.004))
    else:
        recorder(actuator_application(1))
        before = stream.getvalue()
        with pytest.raises(RuntimeError, match='record budget'):
            recorder(actuator_application(2))
    assert stream.getvalue() == before


def test_motor_journal_does_not_silently_accept_short_writes():
    class ShortWrite(io.StringIO):
        def write(self, value):
            return super().write(value[:1])
    with pytest.raises(OSError, match='Incomplete actuator command recording write'):
        actuator_recording(ShortWrite())


def recording():
    config = dict(settle_s=3., max_loop_gap_s=.25, state_ttl_s=.5, distance_m=3., height_m=1.,
                  initial_reference_height_m=.02, position_tolerance_m=.15,
                  height_tolerance_m=.1, speed_tolerance_m_s=.12, yaw_tolerance_deg=10.)
    mission = dict(passed=True, started_monotonic_s=100., config=dict(mission=config))
    trace, truth = [], []
    schedule = [(0., 'PRIME'), (.2, 'TAKEOFF'), (2., 'HOLD'), (5.2, 'FORWARD'),
                (21.2, 'SETTLE'), (24.4, 'LAND'), (28., 'COMPLETE')]
    for time in np.arange(565)*.05:
        phase = next(phase for start, phase in reversed(schedule) if time >= start)
        u = np.clip((time-5.2)/15., 0., 1.)
        x = 3.*(3*u*u-2*u**3)
        vx = 3.*(6*u-6*u*u)/15.
        z = min(1., .02 + time*.7) if time < 24.4 else max(.02, 1.-(time-24.4)*.28)
        landed = bool(time >= 28.)
        state = dict(receipts=dict(position=100.+time), yaw=0., epoch=0,
                     landed=landed, armed=bool(.2 <= time < 28.))
        trace.append(dict(elapsed_s=float(time), evaluated_monotonic_s=100.+time,
            settle_started_monotonic_s=102.05 if phase == 'FORWARD' else 121.25 if phase == 'LAND' else None,
            phase=phase, state=state))
        truth.append(dict(wall_monotonic_s=100.+time, timestamp=float(time), truth=dict(
            position_nwu=[float(x), 0., float(z)], velocity_nwu=[float(vx), 0., 0.],
            quaternion_flu_to_nwu=[1., 0., 0., 0.], ground_contact=landed,
            ground_contact_force_n=1.4 if landed else 0.)))
    return mission, trace, truth


def test_complete_sampled_recording_checks_both_clocks_and_landing():
    result = assess_recording(*recording())
    assert result['status'] == 'PASS'
    for value in result['endpoints'].values():
        assert value['wall_duration_s'] >= 3.
        assert value['physical_duration_s'] >= 3.
    assert result['landing']['ground_contact']


def reference_recording(tmp_path, yaw):
    mission, trace, truth = recording()
    coefficients = np.zeros((8, 3))
    coefficients[0] = [11., .01, 1.08]
    coefficients[4:, 1] = [-1.4, 3.36, -2.8, .8]
    previous = np.zeros((8, 3))
    previous[0] = coefficients[0]
    saved = dict(polynomial_coefficients=coefficients.tolist(), polynomial_duration_s=1.,
                 start_s=8.89, end_s=12.89, blend_s=.5, blend_delay_s=.005,
                 previous=dict(polynomial_coefficients=previous.tolist()))
    source = tmp_path/'trace.jsonl.gz'
    with gzip.open(source, 'wt') as stream:
        stream.write(json.dumps(dict(continuation_reference=saved))+'\n')
    mission['config']['reference'] = dict(candidate_dir=str(tmp_path),
        expected_trace_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        displacement_saved_m=[0., -.04, 0.], motion_duration_s=1., hold_duration_s=2.,
        position_tolerance_m=.01)
    for record, physical in zip(trace, truth):
        t = record['elapsed_s']
        if 5.2 <= t < 8.25:
            record['phase'] = 'REFERENCE'
        elif 8.25 <= t < 24.4:
            record['phase'] = 'SETTLE'
        record['state']['yaw'] = yaw
        u = np.clip(t-5.2, 0., 1.)
        y = -.04*(3*u*u-2*u**3)
        vy = -.04*(6*u-6*u*u)
        physical['truth']['position_nwu'][:2] = [y*np.sin(yaw), y*np.cos(yaw)]
        physical['truth']['velocity_nwu'] = [vy*np.sin(yaw), vy*np.cos(yaw), 0.]
        physical['truth']['quaternion_flu_to_nwu'] = [np.cos(yaw/2), 0., 0., -np.sin(yaw/2)]
    return mission, trace, truth


@pytest.mark.parametrize('yaw', [0., np.pi/2])
def test_reference_terminal_hold_uses_original_delta_and_initial_heading(tmp_path, yaw):
    result = assess_recording(*reference_recording(tmp_path, yaw))
    assert result['status'] == 'PASS', result
    terminal = result['reference_terminal_hold']
    assert terminal['goal_world_nwu_m'] == pytest.approx([-.04*np.sin(yaw), -.04*np.cos(yaw), 1.])
    assert terminal['max_position_error_m'] < 1e-10
    assert terminal['wall_duration_s'] >= 2.
    assert terminal['window_start_monotonic_s'] == pytest.approx(106.2)


def test_reference_stationary_vehicle_cannot_pass_using_first_flight_tolerance(tmp_path):
    mission, trace, truth = reference_recording(tmp_path, 0.)
    for row in truth:
        row['truth']['position_nwu'][:2] = [0., 0.]
        row['truth']['velocity_nwu'] = [0., 0., 0.]
    result = assess_recording(mission, trace, truth)
    assert all(value['passed'] for value in result['endpoints'].values())
    assert result['landing']['passed']
    assert result['status'] == 'FAIL'
    assert result['reference_terminal_hold']['max_position_error_m'] == pytest.approx(.04)
    # A later successful SETTLE must not hide an error in the original hold.
    mission, trace, truth = reference_recording(tmp_path, 0.)
    during_hold = next(row for row in truth if row['timestamp'] > 6.3)
    during_hold['truth']['position_nwu'][1] += .012
    assert assess_recording(mission, trace, truth)['status'] == 'FAIL'


def test_reference_handover_keeps_preceding_hold_separate_from_reference_clock(tmp_path):
    mission, trace, truth = reference_recording(tmp_path, 0.)
    mission['reference'] = dict(rate_handover=dict(status='RELEASED'))
    for record, physical in zip(trace, truth):
        t = record['elapsed_s']
        if 5.2 <= t < 5.7:
            record['phase'] = 'RATE_HANDOVER'
        elif 5.7 <= t < 8.75:
            record['phase'] = 'REFERENCE'
            record['settle_started_monotonic_s'] = None
        u = np.clip(t-5.7, 0., 1.)
        physical['truth']['position_nwu'][1] = -.04*(3*u*u-2*u**3)
        physical['truth']['velocity_nwu'][1] = -.04*(6*u-6*u*u)
    result = assess_recording(mission, trace, truth)
    assert result['status'] == 'PASS', result
    assert result['endpoints']['RATE_HANDOVER']['wall_duration_s'] >= 3.
    assert result['reference_terminal_hold']['window_start_monotonic_s'] == pytest.approx(106.7)
    assert result['reference_terminal_hold']['position_tolerance_m'] == .01


def test_rate_probe_scores_lifecycle_without_claiming_reference_tracking():
    mission, trace, truth = recording()
    mission['config']['mission']['distance_m'] = 0.
    mission['config']['rate_response'] = dict(preset='balanced_roll_0p1_2p6s')
    for record, physical in zip(trace, truth):
        t = record['elapsed_s']
        if 5.2 <= t < 5.7:
            record['phase'] = 'RATE_HANDOVER'
        elif 5.7 <= t < 8.35:
            record['phase'] = 'RATE_RESPONSE'
        elif 8.35 <= t < 24.4:
            record['phase'] = 'SETTLE'
        physical['truth']['position_nwu'][:2] = [0., 0.]
        physical['truth']['velocity_nwu'] = [0., 0., 0.]
    result = assess_recording(mission, trace, truth)
    assert result['status'] == 'PASS', result
    assert set(result['endpoints']) == {'RATE_HANDOVER', 'LAND'}
    assert 'reference_terminal_hold' not in result
    next(row for row in truth if row['timestamp'] > 22.)['truth']['position_nwu'][0] = .2
    assert assess_recording(mission, trace, truth)['status'] == 'FAIL'


@pytest.mark.parametrize('defect', ['source_hash', 'declared_displacement', 'short_reference_hold'])
def test_reference_terminal_hold_requires_original_source_and_full_window(tmp_path, defect):
    mission, trace, truth = reference_recording(tmp_path, 0.)
    if defect == 'source_hash':
        mission['config']['reference']['expected_trace_sha256'] = '0'*64
    elif defect == 'declared_displacement':
        mission['config']['reference']['displacement_saved_m'] = [0., 0., 0.]
    else:
        for row in trace:
            if row['phase'] == 'REFERENCE' and row['elapsed_s'] >= 8.:
                row['phase'] = 'SETTLE'
    result = assess_recording(mission, trace, truth)
    assert result['status'] == 'BLOCKED', result
    assert not result['passed']


def visual_recording(native=False):
    mission, _, _ = recording()
    # A tilted unit plane gives x=1.6 at z=1, or x=11.3675 at z=.69.
    # These coordinates are independent analytic examples, not the map formula.
    world_origin = np.array([10., 3., -.29]) if native else np.array([0., 0., .02])
    ground = -.31 if native else 0.
    distance = 1.3675 if native else 1.6
    center = [3.02, -.01, -1.505] if native else [3., 0., -1.2]
    mission['config']['visual'] = dict(target_map=dict(
        position_ned_m=center, front_normal_ned=[-.8, 0., -.6], stand_off_m=1.))
    model = dict(native_scene=dict(ground_z_m=ground,
        target_world=dict(position_nwu_m=[13., 3., 1.2], front_normal_nwu=[-.8, 0., .6]),
        frame_registration=dict(world_reference_nwu_m=world_origin.tolist(),
            local_reference_ned_m=[.02, -.01, -.015],
            rotation_nwu_to_ned=[[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]],
            provenance='known fixture world datum and admitted disarmed local datum'))) if native else None
    schedule = [(0., 'PRIME'), (.2, 'TAKEOFF'), (2., 'HOLD'), (5.2, 'ACQUIRE'),
                (5.3, 'ALIGN'), (5.4, 'APPROACH'), (20.5, 'OBSERVE'), (23.7, 'RETREAT'),
                (38.9, 'SETTLE'), (42.1, 'LAND'), (46., 'COMPLETE')]
    trace, truth = [], []
    for time in np.arange(925)*.05:
        phase = next(phase for start, phase in reversed(schedule) if time >= start)
        outgoing, returning = np.clip((time-5.4)/15., 0., 1.), np.clip((time-23.7)/15., 0., 1.)
        x = world_origin[0] + distance*((3*outgoing**2-2*outgoing**3)-(3*returning**2-2*returning**3))
        vx = distance*((6*outgoing-6*outgoing**2)-(6*returning-6*returning**2))/15.
        height = min(1., .02+time*.7) if time < 42.1 else max(.02, 1.-(time-42.1)*.28)
        landed = bool(time >= 46.)
        state = dict(receipts=dict(position=100.+time), yaw=0., epoch=0,
            landed=landed, armed=bool(.2 <= time < 46.))
        trace.append(dict(elapsed_s=float(time), evaluated_monotonic_s=100.+time,
            settle_started_monotonic_s={'ACQUIRE': 102.05, 'RETREAT': 120.55, 'LAND': 138.95}.get(phase),
            phase=phase, state=state, yaw_setpoint_rad=0.))
        row = dict(position_nwu=[float(x), float(world_origin[1]), float(ground+height)],
            velocity_nwu=[float(vx), 0., 0.], quaternion_flu_to_nwu=[1., 0., 0., 0.],
            ground_contact=landed, ground_contact_force_n=1.4 if landed else 0.)
        if native:
            row['native_carriage_position_m'] = 0.
        truth.append(dict(wall_monotonic_s=100.+time, timestamp=float(time), truth=row))
    return mission, trace, truth, model


@pytest.mark.parametrize('native', [False, True])
def test_visual_standoff_intersects_the_tilted_plane_at_hover_height(native):
    mission, trace, truth, model = visual_recording(native)
    result = assess_recording(mission, trace, truth, model_info=model)
    assert result['status'] == 'PASS', result
    assert result['visual_standoff']['goal_world_nwu_m'] == pytest.approx(
        [11.3675, 3., .69] if native else [1.6, 0., 1.])
    assert result['visual_standoff']['signed_plane_distance_m'] == pytest.approx(1.)
    assert result['endpoints']['RETREAT']['horizontal_error_m'] < 1e-9
    assert result['endpoints']['RETREAT']['height_error_m'] < 1e-9


def test_native_ground_and_fixed_map_evidence_also_apply_without_vision():
    mission, trace, truth = recording()
    model = dict(native_scene=dict(ground_z_m=-.31))
    for row in truth:
        row['truth']['position_nwu'] = (np.asarray(row['truth']['position_nwu']) + [10., 3., -.31]).tolist()
        row['truth']['native_carriage_position_m'] = 0.
    result = assess_recording(mission, trace, truth, model_info=model)
    assert result['status'] == 'PASS', result
    assert result['fixed_map_consistency']['passed']
    assert result['landing']['height_error_m'] < 1e-9
    assert assess_recording(mission, trace, truth)['status'] == 'FAIL'
    del truth[100]['truth']['native_carriage_position_m']
    missing = assess_recording(mission, trace, truth, model_info=model)
    assert missing['status'] == 'BLOCKED'
    assert 'native_carriage_position_m' in missing['reason']
    truth[100]['truth']['native_carriage_position_m'] = .000002
    moved = assess_recording(mission, trace, truth, model_info=model)
    assert moved['status'] == 'FAIL'
    assert moved['reason'] == 'native_carriage_moved'


def test_native_visual_map_is_checked_against_frozen_registration():
    mission, trace, truth, model = visual_recording(True)
    mission['config']['visual']['target_map']['position_ned_m'][0] += .2
    result = assess_recording(mission, trace, truth, model_info=model)
    assert result['status'] == 'FAIL'
    assert result['reason'] == 'target_map_registration_mismatch'
    del model['native_scene']['frame_registration']
    result = assess_recording(mission, trace, truth, model_info=model)
    assert result['status'] == 'BLOCKED'
    assert 'frame_registration' in result['reason']


def test_native_map_registration_uses_nonzero_datums_and_rejects_stale_or_armed_state():
    mission, _, _, model = visual_recording(True)
    native = model['native_scene']
    del native['frame_registration']
    plant = SimpleNamespace(identity=model, data=SimpleNamespace(time=12.),
                            takeoff_world=np.array([10., 3., -.29]))
    telemetry = dict(local_time=11.99, attitude_time=11.99, heartbeat_time=11.8,
        local_position=[.02, -.01, -.015], quaternion=[1., 0., 0., 0.], armed=False)
    config = dict(visual=dict(target_map=dict(stand_off_m=1.)))
    register_native_map(plant, telemetry, config)
    assert config['visual']['target_map']['position_ned_m'] == pytest.approx([3.02, -.01, -1.505])
    assert config['visual']['target_map']['front_normal_ned'] == pytest.approx([-.8, 0., -.6])
    assert native['frame_registration']['world_reference_nwu_m'] == [10., 3., -.29]
    registered = json.dumps(native['frame_registration'], sort_keys=True)
    for defect in (dict(local_time=11.), dict(armed=True)):
        with pytest.raises(ValueError, match='disarmed'):
            register_native_map(plant, telemetry | defect, config)
        assert json.dumps(native['frame_registration'], sort_keys=True) == registered


def test_coverage_bracket_is_not_a_state_inside_the_decision_window():
    mission, trace, truth = recording()
    event = next(row for row in trace if row['phase'] == 'FORWARD')
    start = event['settle_started_monotonic_s']
    previous = max((row for row in truth if row['wall_monotonic_s'] < start),
                   key=lambda row: row['wall_monotonic_s'])
    previous['truth']['position_nwu'][2] = .895
    assert assess_recording(mission, trace, truth)['status'] == 'PASS'
    inside = next(row for row in truth if row['wall_monotonic_s'] >= start)
    inside['truth']['position_nwu'][2] = .895
    assert assess_recording(mission, trace, truth)['status'] == 'FAIL'


def test_decision_time_is_not_inferred_from_receipts():
    mission, trace, truth = recording()
    for row in trace:
        del row['evaluated_monotonic_s']
    result = assess_recording(mission, trace, truth)
    assert result['status'] == 'BLOCKED'
    assert 'evaluated_monotonic_s' in result['reason']


@pytest.mark.parametrize('defect', ['missing_phase', 'missing_landing', 'truth_gap', 'trace_gap',
                                  'clock_reverse', 'stale_receipt', 'invalid_quaternion', 'epoch', 'missing_contact'])
def test_partial_or_invalid_recording_is_blocked(defect):
    mission, trace, truth = recording()
    if defect == 'missing_phase':
        trace = [r for r in trace if r['phase'] != 'FORWARD']
    elif defect == 'missing_landing':
        truth = [r for r in truth if r['timestamp'] < 24.4]
    elif defect == 'truth_gap':
        del truth[250:260]
    elif defect == 'trace_gap':
        del trace[250:260]
    elif defect == 'clock_reverse':
        truth[100]['timestamp'] = truth[99]['timestamp']
    elif defect == 'stale_receipt':
        for row in trace[100:125]:
            row['state']['receipts']['position'] = trace[99]['state']['receipts']['position']
    elif defect == 'invalid_quaternion':
        truth[100]['truth']['quaternion_flu_to_nwu'] = [0., 0., 0., 0.]
    elif defect == 'epoch':
        trace[100]['state']['epoch'] = 1
    else:
        for row in truth:
            row['truth'].pop('ground_contact')
    result = assess_recording(mission, trace, truth)
    assert result['status'] == 'BLOCKED', result
    assert not result['passed']


@pytest.mark.parametrize('defect', ['slow_physics', 'fast_physics', 'missed_goal', 'not_landed'])
def test_observed_clock_or_physics_failure_is_not_promoted(defect):
    mission, trace, truth = recording()
    for row in truth:
        if defect in ('slow_physics', 'fast_physics'):
            row['timestamp'] *= .8 if defect == 'slow_physics' else 1.2
        elif defect == 'missed_goal' and row['timestamp'] > 22:
            row['truth']['position_nwu'][0] += 1.
        elif defect == 'not_landed':
            row['truth'].update(ground_contact=False, ground_contact_force_n=0.)
    assert assess_recording(mission, trace, truth)['status'] == 'FAIL'


def fusion_log():
    stamps = np.arange(11)*1_000_000
    flags = {field: np.zeros(11, dtype=int) for field in ('cs_opt_flow', 'cs_rng_hgt',
        'cs_gnss_pos', 'cs_gnss_vel', 'cs_gps_hgt', 'cs_gnss_yaw', 'cs_ev_pos', 'cs_ev_vel', 'cs_ev_hgt', 'cs_ev_yaw')}
    flags.update(timestamp=stamps, cs_opt_flow=np.ones(11, dtype=int), cs_rng_hgt=np.ones(11, dtype=int))
    topics = dict(vehicle_status=dict(timestamp=stamps, arming_state=np.array([1, 1, *([2]*7), 1, 1])),
                  estimator_status_flags=flags)
    return SimpleNamespace(file_corruption=False, dropouts=[], get_dataset=lambda name: SimpleNamespace(data=topics[name])), topics


@pytest.mark.parametrize('defect,expected', [(None, 'PASS'), ('flow_stopped', 'FAIL'), ('range_stopped', 'FAIL'),
    ('gps_velocity', 'FAIL'), ('ev_yaw', 'FAIL'), ('missing_field', 'BLOCKED'),
    ('truncated_armed', 'BLOCKED'), ('missing_flags_tail', 'BLOCKED'), ('dropout', 'BLOCKED')])
def test_fusion_requires_complete_armed_window(tmp_path, monkeypatch, defect, expected):
    import pyulog
    log, topics = fusion_log()
    flags = topics['estimator_status_flags']
    if defect in ('flow_stopped', 'range_stopped'):
        flags['cs_opt_flow' if defect == 'flow_stopped' else 'cs_rng_hgt'][5] = 0
    elif defect in ('gps_velocity', 'ev_yaw'):
        flags['cs_gnss_vel' if defect == 'gps_velocity' else 'cs_ev_yaw'][5] = 1
    elif defect == 'missing_field':
        del flags['cs_gnss_yaw']
    elif defect == 'truncated_armed':
        topics['vehicle_status']['arming_state'][-2:] = 2
    elif defect == 'missing_flags_tail':
        topics['estimator_status_flags'] = {k: v[:8] for k, v in flags.items()}
    elif defect == 'dropout':
        log.dropouts = [SimpleNamespace(timestamp=5_000_000, duration=10)]
    monkeypatch.setattr(pyulog, 'ULog', lambda *args, **kwargs: log)
    (tmp_path/'log').mkdir()
    (tmp_path/'log/test.ulg').write_bytes(b'parser supplied by fixture')
    result = fusion_evidence(tmp_path)
    assert result['status'] == expected, result


def test_existing_flow_recording_does_not_claim_one_times_clock():
    root = Path(__file__).resolve().parents[3]
    directory = root/'onboard/.agents/runs/onb-ff1/pc_preparation/flow-linked'
    if not (directory/'mission/summary.json').exists():
        pytest.skip('External historical flow-linked recording is not distributed')
    mission = json.loads((directory/'mission/summary.json').read_text())
    trace = [json.loads(line) for line in (directory/'mission/trace.jsonl').read_text().splitlines()]
    truth = [json.loads(line) for line in (directory/'truth.jsonl').read_text().splitlines()]
    result = assess_recording(mission, trace, truth)
    assert result['status'] == 'FAIL'
    assert result['reason'] == 'host_physics_clock_drift'
    assert result['clock_offset_spread_s'] > 1.
    fusion = fusion_evidence(directory/'px4')
    assert fusion['status'] == 'PASS', fusion


def test_cut_ulog_is_reported_without_losing_the_evidence_result(tmp_path):
    # Genuine ULog header followed by an incomplete 3-byte message header.
    (tmp_path/'log').mkdir()
    (tmp_path/'log/cut.ulg').write_bytes(b'ULog\x01\x12\x35\x01' + (1_000_000).to_bytes(8, 'little') + b'\x01')
    result = fusion_evidence(tmp_path)
    assert result['status'] == 'BLOCKED'
    assert not result['passed']


def test_external_endpoint_keeps_peer_explicit_and_clock_domains_separate():
    local = mission_endpoint(SimpleNamespace(instance=81, external_mission=True))
    assert local['fixture_port'] == 19162
    assert local['mission_port'] == 19163
    assert local['mission_clock'] == 'shared_host_monotonic'
    remote = mission_endpoint(SimpleNamespace(instance=81, external_mission=True,
        fixture_host='10.0.0.2', mission_host='10.0.0.3'))
    assert (remote['fixture_host'], remote['mission_host']) == ('10.0.0.2', '10.0.0.3')
    assert remote['mission_clock'] == 'independent_host_monotonic'
    for fixture, mission, external in [('0.0.0.0', '10.0.0.3', True),
            ('10.0.0.2', '255.255.255.255', True), ('10.0.0.2', '224.0.0.1', True),
            ('127.0.0.1', '10.0.0.3', True), ('10.0.0.2', '10.0.0.3', False)]:
        with pytest.raises(ValueError):
            mission_endpoint(SimpleNamespace(instance=81, external_mission=external,
                fixture_host=fixture, mission_host=mission))


@pytest.mark.parametrize('fault', [None, 'binary', 'aircraft', 'compiled_model', 'period', 'digest'])
def test_rate_adapter_binds_actual_fixture_files_without_mutating_declared_identity(tmp_path, fault):
    binary = tmp_path/'build/px4_sitl_default/bin/px4'
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b'fixed-local-SITL-binary')
    registry, metadata = tmp_path/'aircraft.json', tmp_path/'plant.json'
    registry.write_text(json.dumps(dict(plant_metadata=metadata.name)))
    metadata.write_text(json.dumps(dict(mass_kg=.142, motor_time_constant_s=.04)))
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    model = dict(profile='asm2_px4_roll_reference_inverse_v1', firmware_commit='a'*40,
                 binary_sha256=digest(binary), control_rate_hz=50., physics_dt_s=.001,
                 metadata=dict(registry_sha256=digest(registry), sha256=digest(metadata)))
    adapter = dict(profile='asm2_px4_roll_reference_inverse_v1', model_identity=model,
        model_sha256=hashlib.sha256(json.dumps(model, sort_keys=True, separators=(',', ':')).encode()).hexdigest())
    before = json.dumps(adapter, sort_keys=True)
    compiled = dict(source_sha256={str(registry): digest(registry), str(metadata): digest(metadata)}, physics_dt_s=.001)
    settings = dict(rate_hz=50.)
    if fault == 'binary':
        binary.write_bytes(b'another-local-SITL-binary')
    elif fault == 'aircraft':
        metadata.write_text(json.dumps(dict(mass_kg=.1326, motor_time_constant_s=.04)))
    elif fault == 'compiled_model':
        compiled['source_sha256'][str(metadata)] = '0'*64
    elif fault == 'period':
        settings['rate_hz'] = 20.
    elif fault == 'digest':
        adapter['model_sha256'] = '0'*64
        before = json.dumps(adapter, sort_keys=True)
    if fault is None:
        receipt = rate_adapter_fixture_identity(adapter, settings, firmware=tmp_path,
            firmware_commit='a'*40, aircraft=registry, plant_identity=compiled)
        assert receipt['local_binary_sha256'] == digest(binary)
        assert receipt['plant_metadata_sha256'] == digest(metadata)
        assert receipt['scope'] == 'LOCAL_FIXTURE_FILES_NOT_REMOTE_BINARY_ATTESTATION'
    else:
        with pytest.raises(ValueError, match='rate_adapter_'):
            rate_adapter_fixture_identity(adapter, settings, firmware=tmp_path,
                firmware_commit='a'*40, aircraft=registry, plant_identity=compiled)
    assert json.dumps(adapter, sort_keys=True) == before


@pytest.mark.parametrize('clock,expected', [('shared_host_monotonic', 'PASS'),
                                         ('independent_host_monotonic', 'BLOCKED')])
def test_collected_mission_uses_only_qualified_clock_for_physics(tmp_path, monkeypatch, clock, expected):
    import rm27_sim.autopilot.first_flight as module
    mission, trace, truth = recording()
    sources = {'first_flight.py': 'a' * 64}
    mission['config']['admission'] = dict(profile_id='unique-fixture', source_sha256=sources)
    mission.update(source_sha256=sources, sources_unchanged=True)
    (tmp_path/'mission').mkdir()
    (tmp_path/'mission-config.json').write_text(json.dumps(mission['config']))
    (tmp_path/'mission/summary.json').write_text(json.dumps(mission))
    (tmp_path/'mission/trace.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in trace))
    (tmp_path/'truth.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in truth))
    for name in ('model.json', 'parameters.txt'):
        (tmp_path/name).write_text('{}')
    (tmp_path/'summary.json').write_text(json.dumps(dict(runner_unchanged=True,
        execution=dict(mode='external', mission_clock=clock))))
    monkeypatch.setattr(module, 'fusion_evidence', lambda path: dict(passed=True, status='PASS'))
    if clock == 'independent_host_monotonic':
        monkeypatch.setattr(module, 'assess_recording', lambda *a: pytest.fail('Unmapped cross-host clock was evaluated'))
    result = assess_output(tmp_path)
    assert result['status'] == expected
    assert result['passed'] == (expected == 'PASS')
    assert result['mission']['passed']
    if expected == 'BLOCKED':
        assert result['sampled_physics']['reason'] == 'cross_host_decision_clock_not_mapped'
    else:
        # A successful mission cannot hide an incomplete or changed new motor
        # journal. Historical summaries without this field remain supported.
        baseline = dict(result)
        journal = tmp_path/'actuator_commands.jsonl'
        with journal.open('x') as stream:
            recorder = actuator_recording(stream)
            for index in range(3):
                recorder(actuator_application(index))
        recorded = journal.read_bytes()
        result['actuator_recording'] = recorder.summary(journal, expected_end_sim_s=.012, failure=None)
        assert assess_output(tmp_path, result)['status'] == 'PASS'
        journal.write_text('changed recording\n')
        assert assess_output(tmp_path, result)['status'] == 'BLOCKED'
        journal.write_bytes(recorded)
        result['actuator_recording'].update(status='FAIL', complete=False)
        assert assess_output(tmp_path, result)['status'] == 'FAIL'
        (tmp_path/'summary.json').write_text(json.dumps(baseline))
    # Importing another run's result must invalidate the earlier collected result.
    mission['config']['admission']['profile_id'] = 'another-fixture'
    (tmp_path/'mission/summary.json').write_text(json.dumps(mission))
    result = assess_output(tmp_path)
    assert result['status'] == 'BLOCKED'
    assert 'mission_configuration_does_not_match_fixture' in result['evidence_error']
    assert 'mission' not in result
    # Missing/mismatched collection cannot hide an already observed fixture failure.
    result['failure'] = 'bounded_fixture_timeout'
    (tmp_path/'summary.json').write_text(json.dumps(result))
    result = assess_output(tmp_path)
    assert result['status'] == 'FAIL'
    assert result['evidence_status'] == 'BLOCKED'
