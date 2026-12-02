"""Run accepted sysid.tools motor fits on an explicit, unchanged QuadPlant profile.

This is an open-loop plant demo, not flight-log replay or a flight controller.
Only the common thrust curve and motor lag are accepted from the website result.
"""

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import time

import mujoco
import numpy as np


def motor_fit(result):
    coefficients = np.asarray(result['thrust_coefficients'], dtype=float)
    tau = float(result['tau_s'])
    if coefficients.shape != (4, 3) or not np.isfinite(coefficients).all():
        raise ValueError('Expected four finite quadratic thrust polynomials in N')
    if not np.array_equal(coefficients, np.tile(coefficients[0], (4, 1))):
        raise ValueError('This QuadPlant adapter requires the same curve for all four motors')
    constant, linear, quadratic = coefficients[0]
    if constant != 0 or linear <= 0 or quadratic < 0 or not np.isfinite(tau) or tau <= 0:
        raise ValueError('Requires zero idle thrust, a monotone thrust curve and positive tau_s')
    return coefficients[0], tau


def command_for_force(force, curve):
    _, linear, quadratic = curve
    return 2 * force / (linear + np.sqrt(linear**2 + 4 * quadratic * force))


def load_plant(profile_path, result):
    """Adapt the frozen v0.1.0 QuadPlant caches in memory; never write its files."""
    curve, tau = motor_fit(result)
    spec = importlib.util.spec_from_file_location('sysid_demo_profile', profile_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plant = module.QuadPlant()
    if (plant.model.nu, plant.model.nq, plant.model.nv) != (4, 7, 6):
        raise ValueError('Requires a four-motor, single-free-body QuadPlant')
    # This explicit experimental adapter uses the existing profile's step/reset.
    # Those read these cached values rather than re-reading custom MJCF numerics.
    plant._thrust_polynomial = curve.copy()
    plant._motor_tau = tau
    plant.model.numeric('thrust_polynomial_N').data[:] = curve
    plant.model.numeric('motor_time_constant_s').data[:] = tau
    plant.model.actuator_ctrlrange[:] = [0, np.sum(curve)]
    trim_force = plant.model.key_ctrl[plant.model.key('hover').id].copy()
    plant._hover_command = command_for_force(trim_force, curve)
    if np.any(plant.hover_command <= 0) or np.any(plant.hover_command >= 1):
        raise ValueError('The fitted motors cannot support this profile at hover')
    plant.reset()
    return plant, module, curve, trim_force


def collective_scale(seconds, mode):
    if mode == 'pulse':
        if 1.0 <= seconds < 1.4:
            return 1.08
        if 1.4 <= seconds < 1.8:
            return 0.92
    return 1.0


def run(profile_path, result_path, output, *, seconds=4.0, mode='pulse', view=False):
    if not np.isfinite(seconds) or not 0 < seconds <= 30 or mode not in ('hover', 'pulse'):
        raise ValueError('Use 0 < seconds <= 30 and mode hover or pulse')
    output = Path(output)
    if output.exists():
        raise ValueError(f'Output already exists: {output}')
    profile_path, result_path = Path(profile_path).resolve(), Path(result_path).resolve()
    result = json.loads(result_path.read_text())
    # Hash source files before compiling/loading. The profile itself also checks
    # the pinned ASM2 geometry. Preserve the complete independent profile folder.
    protected = [Path(__file__).resolve(), result_path, *sorted(p for p in profile_path.parent.rglob('*')
                                    if p.is_file() and '__pycache__' not in p.parts)]
    hashes = {str(path): sha256(path.read_bytes()).hexdigest() for path in protected}
    plant, module, curve, trim_force = load_plant(profile_path, result)
    proxy_path = module.ASM2_PROXY.resolve()
    hashes[str(proxy_path)] = sha256(proxy_path.read_bytes()).hexdigest()
    output.mkdir(parents=True)
    (output / 'sysid-result.json').write_text(json.dumps(result, indent=2) + '\n')

    viewer_context = nullcontext(None)
    if view:
        from mujoco import viewer as mj_viewer
        viewer_context = mj_viewer.launch_passive(plant.model, plant.data)

    dt = float(plant.model.opt.timestep)
    steps = int(np.ceil(seconds / dt))
    sample_every = max(1, round(.01 / dt))
    frame_every = max(1, round(1 / (30 * dt)))
    initial_position = plant.data.qpos[:3].copy()
    finite = True
    completed_steps = 0
    with viewer_context as viewer, (output / 'trajectory.csv').open('w', newline='') as stream:
        if viewer is not None:
            viewer.cam.lookat[:] = initial_position
            viewer.cam.distance = .55
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -22
        writer = csv.writer(stream)
        writer.writerow(['time_s', 'x_m', 'y_m', 'z_m', 'vz_m_s', 'az_last_step_m_s2',
                         'wx_rad_s', 'wy_rad_s', 'wz_rad_s',
                         *[f'command_{i}' for i in range(1, 5)],
                         *[f'applied_force_{i}_N' for i in range(1, 5)]])
        start_wall = time.monotonic()
        for step in range(steps):
            if viewer is not None and step % frame_every == 0:
                if not viewer.is_running():
                    break
                viewer.sync()
                time.sleep(max(0, start_wall + step * dt - time.monotonic()))
            scale = collective_scale(step * dt, mode)
            command = command_for_force(trim_force * scale, curve)
            plant.step(command)
            completed_steps = step + 1
            finite = bool(np.isfinite(plant.data.qpos).all() and np.isfinite(plant.data.qvel).all())
            if completed_steps % sample_every == 0 or completed_steps == steps or not finite:
                writer.writerow([plant.data.time, *plant.data.qpos[:3], plant.data.qvel[2],
                                 plant.data.qacc[2], *plant.data.qvel[3:6],
                                 *command, *plant.data.actuator_force])
            if not finite:
                break
        if viewer is not None and viewer.is_running():
            viewer.sync()

    unchanged = all(sha256(Path(path).read_bytes()).hexdigest() == value for path, value in hashes.items())
    body = plant.model.body('uav')
    summary = dict(
        passed=finite and unchanged and completed_steps == steps,
        run_kind='live_view_open_loop' if view else 'headless_open_loop',
        mode=mode, requested_seconds=seconds, simulated_seconds=float(plant.data.time),
        steps=completed_steps, timestep_s=dt, mujoco_version=mujoco.__version__,
        model_accuracy_status='NOT_QUALIFIED', controller='none',
        initial_position_m=initial_position.tolist(), final_position_m=plant.data.qpos[:3].tolist(),
        final_velocity_m_s=plant.data.qvel[:3].tolist(),
        final_body_rate_rad_s=plant.data.qvel[3:6].tolist(),
        accepted_sysid_fit=dict(thrust_polynomial_N=curve.tolist(), motor_tau_s=float(result['tau_s'])),
        retained_profile_parameters=dict(
            mass_kg=float(body.mass[0]), mass_status='user_measured',
            principal_inertia_kg_m2=body.inertia.tolist(), inertia_status='placeholder',
            center_of_mass_body_m=body.ipos.tolist(), center_of_mass_status='assumed_profile_origin',
            yaw_moment_per_thrust_m=plant.model.actuator_gear[:, 5].tolist(),
            yaw_status='provisional_conversion_of_rough_Ktau_over_Izz_27',
            rotor_sites_status='original_profile_log_coordinates_in_PX4_order'),
        unused_sysid_parameters={key: result.get(key) for key in ('I_xx', 'I_yy', 'I_zz', 'K_tau')},
        unused_reason='Motor-only adapter: inertia/yaw require separate physical validation and an explicit model revision.',
        website_inertia_status=('NONPHYSICAL' if any(float(result.get(key, 0)) <= 0
                                                   for key in ('I_xx', 'I_yy', 'I_zz')) else 'NOT_VALIDATED'),
        assumptions=['Airborne hover initialization with motors already at trim; no takeoff.',
                     'No controller, wind, voltage model, aerodynamic drag or ground effect.',
                     'Pulse scales trim thrust +8% for 1.0-1.4 s, -8% for 1.4-1.8 s; then trim.',
                     'Only thrust curve and lag are replaced in memory; no profile promotion.'],
        sources_unchanged=unchanged, source_sha256=hashes)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True, help='Explicit v0.1.0 plant.py')
    parser.add_argument('--sysid-result', type=Path, required=True, help='Raw sysid.tools result JSON')
    parser.add_argument('--output', type=Path, default=None, help='New directory; defaults under artifacts/quad-132p6g/')
    parser.add_argument('--seconds', type=float, default=4.0)
    parser.add_argument('--mode', choices=['hover', 'pulse'], default='pulse')
    parser.add_argument('--view', action='store_true', help='Passive MuJoCo viewer at real time')
    args = parser.parse_args()
    output = args.output or Path('artifacts/quad-132p6g') / datetime.now(timezone.utc).strftime('sysid-demo_%Y%m%dT%H%M%S%fZ')
    try:
        summary = run(args.profile, args.sysid_result, output, seconds=args.seconds, mode=args.mode, view=args.view)
    except (ValueError, OSError) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps(dict(passed=summary['passed'], output=str(output.resolve()),
                         simulated_seconds=summary['simulated_seconds'],
                         final_position_m=summary['final_position_m'],
                         model_accuracy_status=summary['model_accuracy_status']), indent=2))
    if not summary['passed']:
        parser.exit(1)


if __name__ == '__main__':
    main()
