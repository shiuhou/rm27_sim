"""Validate a frozen original sysid.tools run on held-out recorded motor inputs.

Low-rate acceleration is scored at its native timestamps. Exploratory replay
does not bypass or pass ulog_identification's existing 25 ms qualification gate.
"""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from rm27_sim.experiments import ulog_identification as log_workflow
from rm27_sim.experiments.sysid_motor_demo import command_for_force, motor_fit, collective_scale
from rm27_sim.integration.field import expanded_root


ROTOR_ORDER = ('rotor_1', 'rotor_3', 'rotor_0', 'rotor_2')


def inertia_tensor(result):
    values = np.array([result[key] for key in ('I_xx', 'I_yy', 'I_zz')], dtype=float)
    log_workflow.require(np.isfinite(values).all() and np.all(values > 0)
                         and 2 * values.max() <= values.sum(), 'Nonphysical identified inertia')
    return np.diag(values)


def compile_candidate(proxy, result, *, identified_inertia):
    curve, _ = motor_fit(result)
    scene = expanded_root(proxy)
    body = scene.find('worldbody/body')
    body.set('name', 'uav')
    body.set('pos', '0 0 0.35')
    if identified_inertia:
        tensor = inertia_tensor(result)
        inertial = body.find('inertial')
        inertial.attrib.pop('quat', None)
        inertial.attrib.pop('diaginertia', None)
        inertial.set('fullinertia', ' '.join(str(tensor[i, j]) for i, j in
                                            ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))))
    coefficient = float(result['K_tau'])
    log_workflow.require(np.isfinite(coefficient) and coefficient > 0, 'Invalid torque coefficient')
    scene.remove(scene.find('actuator'))
    actuators = ET.SubElement(scene, 'actuator')
    for index, (site, sign) in enumerate(zip(ROTOR_ORDER, (-1, -1, 1, 1)), 1):
        ET.SubElement(actuators, 'motor', name=f'motor_{index}', site=site,
                      gear=f'0 0 1 0 0 {sign * coefficient}', ctrllimited='true',
                      ctrlrange=f'0 {sum(curve)}')
    world = scene.find('worldbody')
    ET.SubElement(world, 'geom', name='ground', type='plane', size='2 2 .01')
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding='unicode'))
    log_workflow.require((model.nu, model.nq, model.nv, model.na) == (4, 7, 6, 0),
                         'Expected one free quadrotor without a second motor filter')
    log_workflow.require(np.allclose(model.body('uav').ipos, 0), 'Requires supplied COM at origin')
    return model, scene


def sample_exploratory(flight, start, stop, step):
    """Keep high-rate input/attitude gates; disclose native acceleration cadence."""
    time = start + np.arange(round((stop - start) / step) + 1) * step
    motor_time = flight.times('actuator_motors', 'timestamp')
    gaps = {'motor': log_workflow.check_coverage(motor_time, start, stop)}
    indices = np.searchsorted(motor_time, time + 1e-11, side='right') - 1
    motors = flight.topic('actuator_motors')
    command = log_workflow.vector(motors, 'control', 4)[indices]
    log_workflow.require(np.isfinite(command).all() and command.min() >= 0 and command.max() <= 1,
                         'Invalid motor commands')
    if 'reversible_flags' in motors:
        log_workflow.require(not np.any(motors['reversible_flags'][indices] & 15), 'Reversible motors unsupported')
    attitude = flight.topic('vehicle_attitude')
    attitude_time = flight.times('vehicle_attitude')
    gaps['attitude'] = log_workflow.check_coverage(attitude_time, start, stop)
    selection = (attitude_time >= start) & (attitude_time <= stop)
    if 'quat_reset_counter' in attitude:
        resets = attitude['quat_reset_counter'][selection]
        log_workflow.require(np.all(resets == resets[0]), 'Attitude reset in selected window')
    quaternion = log_workflow.vector(attitude, 'q', 4)
    log_workflow.require(np.allclose(np.linalg.norm(quaternion, axis=1), 1, atol=.01), 'Invalid quaternion')
    rotation = (log_workflow.ENU_FROM_NED @ Slerp(attitude_time,
                Rotation.from_quat(quaternion, scalar_first=True))(time).as_matrix()
                @ log_workflow.FLU_FROM_FRD)
    gyro_time = flight.times('vehicle_angular_velocity')
    gaps['gyro'] = log_workflow.check_coverage(gyro_time, start, stop)
    rates = log_workflow.vector(flight.topic('vehicle_angular_velocity'), 'xyz') @ log_workflow.FLU_FROM_FRD
    rates = np.column_stack([np.interp(time, gyro_time, column) for column in rates.T])
    accel_time = flight.times('vehicle_acceleration')
    log_workflow.require(accel_time[0] <= start and stop <= accel_time[-1], 'Acceleration coverage missing')
    lower = np.searchsorted(accel_time, start, side='right') - 1
    upper = np.searchsorted(accel_time, stop, side='left')
    intervals = np.diff(accel_time[lower:upper + 1])
    gaps['acceleration'] = float(intervals.max())
    # Reject actual dropouts even for this low-rate diagnostic. This is not a
    # replacement for the separate, unchanged 25 ms qualification requirement.
    log_workflow.require(intervals.max() <= 1.5 * np.median(intervals), 'Acceleration dropout in selected window')
    accel = log_workflow.vector(flight.topic('vehicle_acceleration'), 'xyz') @ log_workflow.FLU_FROM_FRD
    specific = np.column_stack([np.interp(time, accel_time, column) for column in accel.T])
    land_time = flight.times('vehicle_land_detected', 'timestamp')
    log_workflow.require(land_time[0] <= start and stop <= land_time[-1], 'Land detector coverage missing')
    land_index = np.searchsorted(land_time, time, side='right') - 1
    log_workflow.require(not np.any(flight.topic('vehicle_land_detected')['ground_contact'][land_index]),
                         'Selected window contains ground contact')
    observed = np.column_stack([specific[:, 2], np.einsum('ij,ij->i', rotation[:, 2], specific) - 9.81, rates])
    log_workflow.require(np.isfinite(observed).all(), 'Nonfinite observations')
    return dict(time=time, command=command, rotation=rotation, observed=observed, gaps=gaps)


def native_thrust_score(flight, start, stop, dense, forces, mass):
    times = flight.times('vehicle_acceleration')
    selected = (times >= start) & (times <= stop)
    times = times[selected]
    observed = -flight.topic('vehicle_acceleration')['xyz[2]'][selected] * mass
    predicted = np.interp(times, dense['time'], forces.sum(axis=1))
    return times, observed, predicted, dict(samples=len(times), **log_workflow.metrics(observed, predicted))


def motor_demo(model, result, output):
    curve, tau = motor_fit(result)
    data = mujoco.MjData(model)
    data.qpos[2] = .35
    trim = np.full(4, model.body('uav').mass[0] * 9.81 / 4)
    state = command_for_force(trim, curve)
    log_workflow.require(np.all((state > 0) & (state < 1)), 'Fit cannot support hover')
    dt = model.opt.timestep
    rows = []
    for index in range(round(4 / dt)):
        command = command_for_force(trim * collective_scale(index * dt, 'pulse'), curve)
        data.ctrl[:] = np.polynomial.polynomial.polyval(state, curve)
        mujoco.mj_step(model, data)
        state += (command - state) * -np.expm1(-dt / tau)
        log_workflow.require(np.isfinite(data.qpos).all() and not data.ncon, 'Demo diverged or contacted ground')
        if index % 100 == 0:
            rows.append([data.time, *data.qpos[:3], *data.qvel[3:6]])
    np.savetxt(output / 'motor_demo.csv', rows, delimiter=',',
               header='time_s,x_m,y_m,z_m,roll_rad_s,pitch_rad_s,yaw_rad_s', comments='')
    return dict(status='PASS', kind='headless_open_loop_pulse', seconds=float(data.time),
                initial_height_m=.35, final_position_m=data.qpos[:3].tolist(),
                controller='none', takeoff=False, model_accuracy_status='NOT_QUALIFIED')


def run(manifest, sysid_run, output):
    manifest, sysid_run, output = map(lambda p: Path(p).resolve(), (manifest, sysid_run, output))
    log_workflow.require(not output.exists(), 'Output already exists')
    config = json.loads(manifest.read_text())
    log_workflow.validate_manifest(config)
    website = json.loads((sysid_run / 'summary.json').read_text())
    settings = json.loads((sysid_run / 'settings.json').read_text())
    log_workflow.require(website['passed'] and website['batch_manifest_sha256'] == log_workflow.digest(manifest),
                         'Website run does not match this exact batch')
    log_workflow.require(settings['model']['mass'] == config['mass_kg'], 'Website/batch mass mismatch')
    result_path = sysid_run / 'raw-result.json'
    result = json.loads(result_path.read_text())
    log_workflow.require(result == website['raw_result'], 'Website result modified after fitting')
    motor_fit(result)
    protected = {(manifest.parent / name).resolve(): sha for name, sha in config['protected_sha256'].items()}
    protected.update({(manifest.parent / item['path']).resolve(): item['sha256'] for item in config['logs']})
    for path in (manifest, result_path, Path(__file__).resolve()):
        protected[path] = log_workflow.digest(path)

    def verify():
        for path, expected in protected.items():
            log_workflow.require(log_workflow.digest(path) == expected, f'Source hash mismatch: {path}')

    verify()
    proxy, = [path for path in protected if path.name == 'asm2_isaac_proxy.xml']
    models = {}
    scenes = {}
    for name, identified in (('cad_inertia', False), ('identified_inertia', True)):
        models[name], scenes[name] = compile_candidate(proxy, result, identified_inertia=identified)
        log_workflow.require(np.isclose(models[name].body('uav').mass[0], config['mass_kg']), 'Model/batch mass mismatch')
        positions = np.array([models[name].site(site).pos for site in ROTOR_ORDER])
        log_workflow.require(np.allclose(positions, settings['model']['rotor_positions'], atol=1e-12),
                             'Website/model CAD rotor mapping differs')
    output.mkdir(parents=True)
    for name, scene in scenes.items():
        ET.ElementTree(scene).write(output / f'{name}.xml', encoding='unicode')
    curve, tau = motor_fit(result)
    segments = {}
    pooled = {name: [] for name in models}
    thrust_actual, thrust_predicted = [], []
    strict_gate = {}
    for record in config['logs']:
        flight = log_workflow.FlightLog(manifest.parent / record['path'])
        for number, (start, stop) in enumerate(record['validation'], 1):
            label = f'{record["id"]}_{number}'
            try:
                flight.sample(start - .3, stop, .005)
                strict_gate[label] = dict(status='PASS')
            except ValueError as error:
                strict_gate[label] = dict(status='BLOCKED', reason=str(error))
            dt = models['cad_inertia'].opt.timestep
            dense = sample_exploratory(flight, start - .3, stop, dt)
            warm, stride = round(.3 / dt), round(.005 / dt)
            times = dense['time'][warm::stride]
            measured = dense['observed'][warm::stride]
            forces = np.polynomial.polynomial.polyval(log_workflow.lag(dense['command'], tau, dt), curve)
            native_times, actual, predicted_force, thrust = native_thrust_score(
                flight, start, stop, dense, forces, config['mass_kg'])
            thrust_actual.extend(actual)
            thrust_predicted.extend(predicted_force)
            np.savetxt(output / f'{label}_native_thrust.csv', np.column_stack([native_times, actual, predicted_force]),
                       delimiter=',', header='time_s,observed_total_thrust_N,predicted_total_thrust_N', comments='')
            predictions, results, columns = {}, {}, [times, measured]
            header = ['time_s', *[f'log_{key}' for key in log_workflow.CHANNELS]]
            for name, model in models.items():
                values, _, detail = log_workflow.replay(model, dense, forces, measured, times)
                predictions[name] = values
                results[name] = detail
                pooled[name].append((measured[:, 2:], values[:, 2:]))
                columns.append(values)
                header.extend(f'{name}_{key}' for key in log_workflow.CHANNELS)
            np.savetxt(output / f'{label}.csv', np.column_stack(columns), delimiter=',', header=','.join(header), comments='')
            log_workflow.plot_segment(output / f'{label}.png', times, measured, predictions)
            segments[label] = dict(start_s=start, stop_s=stop, native_thrust=thrust,
                                   data_gaps_s=dense['gaps'], replay=results)
            print(label, 'exploratory replay complete', flush=True)
    pooled_rates = {name: {key: log_workflow.metrics(np.concatenate([pair[0] for pair in pairs])[:, i],
                                                    np.concatenate([pair[1] for pair in pairs])[:, i])
                          for i, key in enumerate(('roll_rad_s', 'pitch_rad_s', 'yaw_rad_s'))}
                    for name, pairs in pooled.items()}
    demo = motor_demo(models['cad_inertia'], result, output)
    verify()
    summary = dict(passed=True, passed_scope='Exploratory pipeline executed; NOT physical-model qualification',
                   model_accuracy_status='NOT_QUALIFIED', mode='headless_recorded_input_replay', mass_kg=config['mass_kg'],
                   mujoco_version=mujoco.__version__, strict_25ms_validation=strict_gate,
                   native_thrust_metrics=log_workflow.metrics(np.array(thrust_actual), np.array(thrust_predicted)),
                   native_thrust_samples=len(thrust_actual), pooled_rates=pooled_rates, segments=segments, demo=demo,
                   total_validation_s=sum(item['stop_s'] - item['start_s'] for item in segments.values()),
                   result=result, source_sha256={str(path): value for path, value in protected.items()},
                   candidate_promoted=False, live_view='NOT_RUN', closed_loop_sitl='NOT_RUN', hardware='NOT_RUN',
                   assumptions=['142 g includes wires/screws; supplied COM and CAD geometry retained.',
                                'Command-only replay; measured attitude/rates injected only at each segment start.',
                                'Initial translation/velocity arbitrary; not a flight-path validation.',
                                'Acceleration interpolated only for exploratory plots, native samples used for thrust scores.',
                                'No drag, voltage compensation, ground effect, or independent Izz identification.',
                                'Both cases use frozen website thrust, lag and yaw coefficient; only inertia differs.',
                                'Positive inertias alone do not establish model accuracy.'])
    log_workflow.write_json(output / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--sysid-run', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    summary = run(args.manifest, args.sysid_run, args.out)
    print(json.dumps({key: summary[key] for key in ('passed', 'model_accuracy_status', 'native_thrust_metrics', 'pooled_rates')}, indent=2))


if __name__ == '__main__':
    main()
