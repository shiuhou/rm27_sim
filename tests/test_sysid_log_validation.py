import json

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rm27_sim.experiments import sysid_log_validation as validation
from rm27_sim.experiments import ulog_identification as workflow


def result():
    return dict(tau_s=.03848, thrust_coefficients=[[0, .72, .69]] * 4,
                I_xx=.000062, I_yy=.000132, I_zz=.000182, K_tau=.00155)


@pytest.fixture
def proxy(tmp_path):
    path = tmp_path / 'model.xml'
    sites = ''.join(f'<site name="rotor_{i}" pos="{x} {y} 0"/>' for i, (x, y) in
                    enumerate(((.0275, .041), (.0275, -.041), (-.0275, -.041), (-.0275, .041))))
    path.write_text(f'''<mujoco><option timestep=".0001" gravity="0 0 -9.81"/>
      <worldbody><body name="drone"><freejoint/>
      <inertial pos="0 0 0" mass=".142" diaginertia=".00011 .00010 .00018"/>{sites}
      </body></worldbody><actuator><general site="rotor_0" dyntype="filterexact" dynprm=".04"/>
      </actuator></mujoco>''')
    return path


def test_candidate_preserves_cad_mass_and_motor_mapping_without_double_filter(proxy):
    before = proxy.read_bytes()
    model, _ = validation.compile_candidate(proxy, result(), identified_inertia=True)
    assert proxy.read_bytes() == before
    assert model.body('uav').mass[0] == pytest.approx(.142)
    assert model.na == 0
    axes = Rotation.from_quat(model.body('uav').iquat, scalar_first=True).as_matrix()
    np.testing.assert_allclose(axes @ np.diag(model.body('uav').inertia) @ axes.T,
                               np.diag([.000062, .000132, .000182]), atol=1e-15)
    data = mujoco.MjData(model)
    data.ctrl[0] = .3
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.qfrc_actuator, .3 * np.array([0, 0, 1, -.041, -.0275, -.00155]))


@pytest.mark.parametrize('identified', [False, True])
@pytest.mark.parametrize('angles', [[0, 0, 0], [25, -18, 71], [-42, 33, -126]])
def test_replay_body_rates_and_wrench_at_arbitrary_attitude(proxy, identified, angles):
    # Exercise a CAD tensor whose principal axes differ from the body axes.
    proxy.write_text(proxy.read_text().replace(
        'diaginertia=".00011 .00010 .00018"',
        'diaginertia=".00011 .00010 .00018" quat=".9238795325112867 0 0 .3826834323650898"'))
    model, _ = validation.compile_candidate(proxy, result(), identified_inertia=identified)
    data = mujoco.MjData(model)
    rotation = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
    data.qpos[:3] = [0, 0, 250]
    data.qpos[3:] = Rotation.from_matrix(rotation).as_quat(scalar_first=True)
    omega = np.array([.7, -.4, .2])
    data.qvel[3:] = omega
    force = np.array([.31, .38, .35, .29])
    data.ctrl[:] = force
    mujoco.mj_forward(model, data)
    # Independent rotor-arm cross products in PX4 order, expressed in FLU.
    arms = np.array([[.0275, -.041, 0], [-.0275, .041, 0],
                     [.0275, .041, 0], [-.0275, -.041, 0]])
    torque = np.cross(arms, np.column_stack([np.zeros((4, 2)), force])).sum(axis=0)
    torque[2] += force @ np.array([-1, -1, 1, 1]) * result()['K_tau']
    inertia = (np.diag([result()[key] for key in ('I_xx', 'I_yy', 'I_zz')]) if identified else
               np.array([[.000105, .000005, 0], [.000005, .000105, 0], [0, 0, .00018]]))
    np.testing.assert_allclose(data.qfrc_actuator[:3], rotation @ [0, 0, sum(force)], atol=1e-12)
    np.testing.assert_allclose(data.qfrc_actuator[3:], torque, atol=1e-12)
    np.testing.assert_allclose(data.qacc[3:],
        np.linalg.solve(inertia, torque - np.cross(omega, inertia @ omega)), atol=1e-9)
    world_velocity = np.empty(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY,
                           model.body('uav').id, world_velocity, 0)
    np.testing.assert_allclose(world_velocity[:3], rotation @ omega, atol=1e-12)


@pytest.mark.parametrize('values', [(-1, 2, 2), (1, 1, 3), (float('nan'), 1, 1)])
def test_rejects_nonphysical_inertia(values):
    fit = result()
    fit.update(zip(('I_xx', 'I_yy', 'I_zz'), values))
    with pytest.raises(ValueError, match='Nonphysical'):
        validation.inertia_tensor(fit)


def test_native_acceleration_scoring_does_not_invent_extra_samples():
    class Flight:
        def times(self, name):
            return np.array([0, .05, .1])

        def topic(self, name):
            return {'xyz[2]': -np.array([10., 10., 10.])}

    dense = {'time': np.linspace(0, .1, 1001)}
    forces = np.full((1001, 4), .355)
    times, actual, predicted, score = validation.native_thrust_score(Flight(), 0, .1, dense, forces, .142)
    assert len(times) == score['samples'] == 3
    np.testing.assert_allclose(actual, predicted)
    assert score['rmse'] == pytest.approx(0, abs=1e-15)
    # The qualification gate stays unchanged despite exploratory interpolation.
    with pytest.raises(ValueError, match='gap'):
        workflow.check_coverage(times, 0, .1)


def test_pulse_demo_uses_142g_trim_and_runs_native_physics(proxy, tmp_path):
    model, _ = validation.compile_candidate(proxy, result(), identified_inertia=False)
    summary = validation.motor_demo(model, result(), tmp_path)
    assert summary['status'] == 'PASS'
    assert summary['seconds'] == pytest.approx(4)
    assert .45 < summary['final_position_m'][2] < .49
    np.testing.assert_allclose(summary['final_position_m'][:2], 0, atol=1e-12)


def test_existing_evidence_is_preserved(tmp_path):
    sentinel = tmp_path / 'original.json'
    sentinel.write_text(json.dumps({'preserved': True}))
    with pytest.raises(ValueError, match='already exists'):
        validation.run(tmp_path / 'missing', tmp_path / 'missing', tmp_path)
    assert json.loads(sentinel.read_text()) == {'preserved': True}
