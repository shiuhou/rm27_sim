from copy import deepcopy
import json
from types import SimpleNamespace
import mujoco
import numpy as np
import pytest

from rm27_sim.experiments import ulog_identification as workflow


def manifest():
    return dict(schema_version=1, mass_kg=.1326, protected_sha256={'model': 'a' * 64},
                logs=[dict(id='flight', path='flight.ulg', sha256='b' * 64, fit_thrust=True,
                           fit=[[1., 2.]], validation=[[3., 4.]])])


@pytest.mark.parametrize('validation', [[[1.5, 2.5]], [[2., 3.]], [[3., 3.1]], [[float('nan'), 4.]]])
def test_rejects_overlap_touching_short_or_nonfinite_windows(validation):
    config = manifest()
    config['logs'][0]['validation'] = validation
    with pytest.raises(ValueError):
        workflow.validate_manifest(config)


def test_requires_train_validation_and_hashes():
    workflow.validate_manifest(manifest())
    config = manifest()
    config['logs'][0]['fit_thrust'] = False
    with pytest.raises(ValueError, match='thrust fitting'):
        workflow.validate_manifest(config)
    config = manifest()
    config['logs'][0]['sha256'] = ''
    with pytest.raises(ValueError, match='SHA-256'):
        workflow.validate_manifest(config)


def test_run_refuses_to_overwrite_existing_results(tmp_path):
    config = tmp_path / 'manifest.json'
    config.write_text(json.dumps(manifest()))
    output = tmp_path / 'results'
    output.mkdir()
    evidence = output / 'evidence.txt'
    evidence.write_text('preserve')
    with pytest.raises(ValueError, match='already exists'):
        workflow.run(config, output)
    assert evidence.read_text() == 'preserve'


def test_wrong_source_hash_fails_before_import_or_fit(tmp_path):
    config = manifest()
    config['profile'] = 'plant.py'
    config['protected_sha256'] = {'plant.py': 'a' * 64, 'profile.xml': 'a' * 64}
    (tmp_path / 'plant.py').write_text('raise RuntimeError("should not import")')
    (tmp_path / 'profile.xml').write_text('<mujoco/>')
    config_path = tmp_path / 'manifest.json'
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        workflow.run(config_path, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_lag_uses_previous_state_and_independent_motors():
    commands = np.tile([.6, .4, .5, 0.], (301, 1))
    states = workflow.lag(commands, .0267, .0001)
    np.testing.assert_array_equal(states[0], np.zeros(4))
    np.testing.assert_allclose(states[-1], commands[0] * (1 - np.exp(-.03 / .0267)), atol=1e-13)


def test_coverage_rejects_missing_or_gapped_data():
    with pytest.raises(ValueError, match='coverage'):
        workflow.check_coverage(np.array([1., 1.01]), .9, 1.01)
    with pytest.raises(ValueError, match='gap'):
        workflow.check_coverage(np.array([1., 1.1]), 1., 1.1)
    assert workflow.check_coverage(np.array([1., 1.005, 1.01]), 1., 1.01) == pytest.approx(.005)


def test_checked_times_rejects_duplicates_and_backwards():
    for ticks in ([1, 1], [2, 1], [0, 1]):
        with pytest.raises(ValueError, match='strictly increasing'):
            workflow.checked_times({'timestamp': ticks}, 'timestamp', 1)


def synthetic_log():
    seconds = np.arange(1001) * .005
    stamps = (1e6 + seconds * 1e6).astype(np.uint64)
    topic = dict(timestamp=stamps, timestamp_sample=stamps)
    motor = dict(topic, **{f'control[{index}]': np.full(len(stamps), .45) for index in range(4)})
    gyro = dict(topic, **{f'xyz[{index}]': np.zeros(len(stamps)) for index in range(3)})
    acceleration = deepcopy(gyro)
    acceleration['xyz[2]'][:] = -9.81
    attitude = dict(topic, **{f'q[{index}]': np.full(len(stamps), float(index == 0)) for index in range(4)})
    attitude['quat_reset_counter'] = np.zeros(len(stamps), dtype=int)
    esc = dict(topic, esc_online_flags=np.full(len(stamps), 15))
    for slot, function in enumerate((104, 102, 101, 103)):
        esc.update({f'esc[{slot}].timestamp': stamps, f'esc[{slot}].actuator_function': np.full(len(stamps), function),
                    f'esc[{slot}].esc_rpm': np.full(len(stamps), function * 100),
                    f'esc[{slot}].failures': np.zeros(len(stamps), dtype=int)})
    topics = dict(actuator_motors=motor, vehicle_angular_velocity=gyro, vehicle_acceleration=acceleration,
                  vehicle_attitude=attitude, battery_status=dict(topic, voltage_v=np.full(len(stamps), 7.6)),
                  esc_status=esc, vehicle_land_detected=dict(topic, ground_contact=np.zeros(len(stamps), dtype=bool)))
    flight = workflow.FlightLog.__new__(workflow.FlightLog)
    flight.origin = int(stamps[0])
    flight.topic = lambda name: topics[name]
    return flight, topics


def test_mapping_uses_function_not_esc_array_order_and_converts_frames():
    flight, _ = synthetic_log()
    values = flight.sample(1., 2., .005)
    np.testing.assert_allclose(values['rpm'][0], [10100, 10200, 10300, 10400])
    np.testing.assert_allclose(values['observed'][:, 0], 9.81)
    np.testing.assert_allclose(values['observed'][:, 1], 0., atol=1e-12)
    np.testing.assert_allclose(values['rotation'][0] @ [0., 0., 1.], [0., 0., 1.])


@pytest.mark.parametrize('failure', ['offline', 'duplicate', 'reset', 'ground', 'reversible', 'esc_failure'])
def test_quality_checks_fail_closed(failure):
    flight, topics = synthetic_log()
    if failure == 'offline':
        topics['esc_status']['esc_online_flags'][210] = 0
    elif failure == 'duplicate':
        topics['esc_status']['esc[0].actuator_function'][:] = 101
    elif failure == 'reset':
        topics['vehicle_attitude']['quat_reset_counter'][210:] = 1
    elif failure == 'ground':
        topics['vehicle_land_detected']['ground_contact'][210] = True
    elif failure == 'reversible':
        topics['actuator_motors']['reversible_flags'] = np.ones(1001, dtype=np.uint16)
    else:
        topics['esc_status']['esc[0].failures'][210] = 1
    with pytest.raises(ValueError):
        flight.sample(1., 2., .005)


def test_quality_inventory_does_not_promote_missing_data():
    flight, topics = synthetic_log()
    del topics['vehicle_attitude']['q[2]']
    del topics['battery_status']
    result = workflow.quality_data(flight)
    assert result['status'] == 'BLOCKED'
    assert result['missing_fields'] == {'vehicle_attitude': ['q[2]']}
    assert result['missing_topics'] == ['battery_status']
    assert not result['usable_intervals_s']


def test_quality_uses_existing_gate_without_requiring_optional_fields():
    flight, topics = synthetic_log()
    del topics['vehicle_attitude']['quat_reset_counter']
    del topics['esc_status']['timestamp']  # Not consumed by the sample gate.
    for slot in range(4):
        del topics['esc_status'][f'esc[{slot}].failures']
    result = workflow.quality_data(flight)
    assert result['status'] == 'PASS'
    for start, end in result['usable_intervals_s']:
        assert end - start == pytest.approx(.5)
        flight.sample(start - workflow.WARMUP_S, end, workflow.SAMPLE_S)


def test_quality_splits_gaps_and_ignores_ground_intervals():
    flight, topics = synthetic_log()
    topics['vehicle_land_detected']['ground_contact'][:100] = True
    topics['vehicle_land_detected']['ground_contact'][900:] = True
    acceleration = topics['vehicle_acceleration']
    keep = (acceleration['timestamp_sample'] < 3_000_000) | (acceleration['timestamp_sample'] > 3_200_000)
    topics['vehicle_acceleration'] = {name: value[keep] for name, value in acceleration.items()}
    result = workflow.quality_data(flight)
    assert result['status'] == 'PASS'
    assert result['streams']['vehicle_acceleration']['gaps_over_25ms'] == 1
    assert result['joint_continuous_count'] == 2
    assert result['usable_intervals_s']
    for start, end in result['usable_intervals_s']:
        assert start - workflow.WARMUP_S >= .5
        assert end < 4.5
        assert end < 2. or start - workflow.WARMUP_S > 2.2


@pytest.mark.parametrize('defect', ['short', 'slow_acceleration', 'invalid_motor', 'duplicate_time', 'esc_mapping'])
def test_quality_blocked_on_profile_defects(defect):
    flight, topics = synthetic_log()
    if defect == 'short':
        for topic in topics.values():
            for field in topic:
                topic[field] = topic[field][:150]  # <0.5 s + warmup.
    elif defect == 'slow_acceleration':
        topics['vehicle_acceleration'] = {name: value[::10] for name, value in topics['vehicle_acceleration'].items()}
    elif defect == 'invalid_motor':
        topics['actuator_motors']['control[0]'][:] = np.nan
    elif defect == 'duplicate_time':
        topics['vehicle_angular_velocity']['timestamp_sample'] = topics['vehicle_angular_velocity']['timestamp_sample'].copy()
        topics['vehicle_angular_velocity']['timestamp_sample'][10] = topics['vehicle_angular_velocity']['timestamp_sample'][9]
    else:
        topics['esc_status']['esc[0].actuator_function'][:] = 101
    result = workflow.quality_data(flight)
    assert result['status'] == 'BLOCKED'
    assert not result['usable_intervals_s']


def fake_ulog(topics):
    return SimpleNamespace(get_dataset=lambda name: SimpleNamespace(data=topics[name]),
        file_corruption=False, msg_info_dict={'ver_sw': 'test-only'}, dropouts=[], start_timestamp=1_000_000)


def test_quality_deduplicates_bytes_and_reports_missing_data(tmp_path, monkeypatch):
    _, topics = synthetic_log()
    del topics['vehicle_angular_velocity']
    log = fake_ulog(topics)
    log.dropouts = [SimpleNamespace(timestamp=1_000_000, duration=17), SimpleNamespace(timestamp=2_000_000, duration=23)]
    calls = []
    monkeypatch.setattr(workflow, 'ULog', lambda *args: calls.append(args) or log)
    paths = [tmp_path / 'first.ulg', tmp_path / 'renamed.ulg']
    for path in paths:
        path.write_bytes(bytes(16))
    result = workflow.quality_logs(paths)
    assert result['status'] == 'BLOCKED'
    assert result['unique_source_count'] == len(calls) == 1
    assert result['inputs'][1]['duplicate_of'] == 0
    source = result['sources'][0]
    assert source['parse_status'] == 'PASS'
    assert source['identification_data']['status'] == 'BLOCKED'
    assert source['identification_data']['missing_topics'] == ['vehicle_angular_velocity']
    assert source['dropout_records']['reported_duration_sum_s'] == pytest.approx(.04)


@pytest.mark.parametrize('defect', ['cut_packet', 'corruption'])
def test_quality_rejects_parser_accepted_damaged_files(tmp_path, monkeypatch, defect):
    _, topics = synthetic_log()
    log = fake_ulog(topics)
    log.file_corruption = defect == 'corruption'
    monkeypatch.setattr(workflow, 'ULog', lambda *args: log)
    path = tmp_path / 'damaged.ulg'
    path.write_bytes(bytes(16) + (b'\x0a\x00Dcut' if defect == 'cut_packet' else b''))
    source = workflow.quality_logs([path])['sources'][0]
    assert source['parse_status'] == 'PASS'
    assert source['identification_data']['status'] == 'BLOCKED'
    assert source['identification_data']['reason'] == 'Corrupted or truncated recording'
    assert not source['identification_data']['usable_intervals_s']


def test_quality_reports_unreadable_and_invalid_files_and_preserves_other_inputs(tmp_path):
    missing = tmp_path / 'missing.ulg'
    invalid = tmp_path / 'not-a-ulog.ulg'
    invalid.write_bytes(b'invalid')
    result = workflow.quality_logs([missing, invalid])
    assert result['status'] == 'BLOCKED'
    assert len(result['sources']) == 2
    assert all(source['parse_status'] == 'FAIL' for source in result['sources'])
    assert all(source['identification_data']['status'] == 'BLOCKED' for source in result['sources'])


def test_quality_cli_preserves_existing_report(tmp_path, monkeypatch):
    output = tmp_path / 'report.json'
    output.write_text('existing evidence')
    monkeypatch.setattr(workflow.sys, 'argv', ['ulog_identification', 'quality', 'missing.ulg', '--out', str(output)])
    with pytest.raises(SystemExit) as error:
        workflow.main()
    assert error.value.code == 2
    assert output.read_text() == 'existing evidence'


def test_fit_is_training_only_and_recovers_synthetic_thrust():
    generator = np.random.default_rng(4)
    command = np.repeat(generator.uniform(.3, .65, size=(80, 4)), 20, axis=0)
    tau = .027
    state = workflow.lag(command, tau, .005)
    thrust = .52 * state + .37 * state**2
    rpm = 25000 * np.sqrt(thrust / .3)
    observed = np.column_stack([thrust.sum(axis=1) / .1326, np.zeros((len(command), 4))])
    values = dict(command=command, rpm=rpm, observed=observed, voltage=np.full(len(command), 7.6))
    segment = workflow.Segment('training', dict(fit_thrust=True), 1., 8., values, 60)
    fitted = workflow.identify([segment], .1326)
    assert fitted['training_only']
    assert fitted['motor_tau_s'] == pytest.approx(tau, abs=1e-5)
    np.testing.assert_allclose(fitted['thrust_polynomial_N'], [0., .52, .37], atol=1e-5)
    assert fitted['rpm_thrust_N_per_25000rpm_squared'] == pytest.approx(.3)


def test_replay_runs_native_hover_and_rejects_clipping():
    model = mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.001"/>
      <worldbody><body name="uav"><freejoint/><inertial mass="0.1326" pos="0 0 0" diaginertia=".0001 .00013 .0002"/>
      <site name="rotor"/></body></worldbody>
      <actuator><motor site="rotor" gear="0 0 1 0 0 0" ctrlrange="0 1"/>
      <motor site="rotor" gear="0 0 1 0 0 0" ctrlrange="0 1"/>
      <motor site="rotor" gear="0 0 1 0 0 0" ctrlrange="0 1"/>
      <motor site="rotor" gear="0 0 1 0 0 0" ctrlrange="0 1"/></actuator></mujoco>''')
    dense_times = .7 + np.arange(801) * .001
    clock = dense_times[300::5]
    dense = dict(time=dense_times, command=np.zeros((801, 4)), rotation=np.tile(np.eye(3), (801, 1, 1)))
    forces = np.full((801, 4), .1326 * 9.81 / 4)
    observed = np.zeros((len(clock), 5))
    observed[:, 0] = 9.81
    simulated, _, result = workflow.replay(model, dense, forces, observed, clock)
    np.testing.assert_allclose(simulated, observed, atol=1e-12)
    assert result['metrics']['pitch_rad_s']['rmse'] == 0
    with pytest.raises(ValueError, match='clip'):
        workflow.replay(model, dense, 10 * forces, observed, clock)
