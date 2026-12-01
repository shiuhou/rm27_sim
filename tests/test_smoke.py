"""Headless regression tests using only Python's standard unittest runner."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fly import (  # noqa: E402
    TakeoffProfile,
    load_simulation,
    make_command,
    rotation_to_euler,
    simulate_headless,
    step_controller,
    wrap_angle,
)


MODEL_PATH = PROJECT_ROOT / "models" / "quadrotor.xml"


class QuadrotorSmokeTest(unittest.TestCase):
    def test_hover_mixer_reconstructs_requested_wrench(self) -> None:
        _, _, controller = load_simulation(MODEL_PATH)
        requested_wrench = np.array([controller.mass * 9.81, 0.0, 0.0, 0.0])
        thrusts = controller.mix_controls(requested_wrench[0], requested_wrench[1:])

        np.testing.assert_allclose(thrusts, np.full(4, 9.81 / 4.0), atol=1e-12)
        np.testing.assert_allclose(
            controller.allocation_matrix @ thrusts, requested_wrench, atol=1e-12
        )

    def test_smooth_takeoff_has_zero_endpoint_vertical_velocity(self) -> None:
        _, data, controller = load_simulation(MODEL_PATH)
        initial_position = controller.read_state(data).position
        command = make_command(initial_position, target_height=1.2)
        profile = TakeoffProfile(initial_position)

        start = profile.evaluate(0.0, command)
        finish = profile.evaluate(profile.duration, command)

        self.assertAlmostEqual(start.position[2], initial_position[2])
        self.assertAlmostEqual(start.velocity[2], 0.0)
        self.assertAlmostEqual(finish.position[2], 1.2)
        self.assertAlmostEqual(finish.velocity[2], 0.0)

    def test_six_second_headless_hover(self) -> None:
        result = simulate_headless(MODEL_PATH, duration=6.0, target_height=1.2)

        self.assertTrue(result.passed, msg="; ".join(result.reasons))
        self.assertGreater(result.final_position[2], 0.5)
        self.assertLess(result.height_error, 0.10)
        self.assertLess(result.horizontal_error, 0.20)
        self.assertTrue(np.all(np.isfinite(result.motor_thrusts)))

    def test_horizontal_position_and_yaw_tracking(self) -> None:
        model, data, controller = load_simulation(MODEL_PATH)
        initial_position = controller.read_state(data).position
        command = make_command(initial_position, target_height=1.2)
        profile = TakeoffProfile(initial_position)

        while data.time < 10.0:
            if data.time >= 3.0:
                command.position[:] = [0.5, 0.4, 1.2]
                command.yaw = math.radians(25.0)
            target = profile.evaluate(data.time, command)
            output = step_controller(model, data, controller, target)

        state = controller.read_state(data)
        euler = rotation_to_euler(state.rotation_body_to_world)
        yaw_error = abs(wrap_angle(command.yaw - euler[2]))

        self.assertLess(np.linalg.norm(command.position - state.position), 0.05)
        self.assertLess(yaw_error, math.radians(1.0))
        self.assertLess(abs(euler[0]), math.radians(2.0))
        self.assertLess(abs(euler[1]), math.radians(2.0))
        self.assertTrue(np.all(output.motor_thrusts >= controller.minimum_thrusts))
        self.assertTrue(np.all(output.motor_thrusts <= controller.maximum_thrusts))


def test_explicit_aircraft_bindings_and_control_clock():
    import xml.etree.ElementTree as ET
    import mujoco
    from fly import QuadrotorController, ControlTarget
    root=ET.parse(MODEL_PATH).getroot()
    root.find("worldbody/body[@name='quadrotor']").set('name','custom_aircraft')
    root.find('.//freejoint').set('name','custom_joint')
    names=tuple(f'custom_motor_{i}' for i in range(4))
    for motor,name in zip(root.find('actuator'),names): motor.set('name',name)
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    a=QuadrotorController(model,body_name='custom_aircraft',joint_name='custom_joint',actuator_names=names)
    b=QuadrotorController(model,body_name='custom_aircraft',joint_name='custom_joint',actuator_names=names,
                         control_dt_s=.005)
    d=mujoco.MjData(model); mujoco.mj_forward(model,d)
    state=a.read_state(d); target=ControlTarget(state.position+[0,0,1],np.zeros(3),0.)
    a.update(d,target); b.update(d,target)
    assert a._vertical_error_integral == model.opt.timestep
    assert b._vertical_error_integral == .005
    np.testing.assert_allclose(a.allocation_matrix,b.allocation_matrix,atol=0,rtol=0)
    np.testing.assert_allclose(a.allocation_matrix@a.mix_controls(9.81,np.zeros(3)),[9.81,0,0,0],atol=1e-12)


def test_approach_reference_is_continuous_and_finishes_moving():
    import json
    from rm27_sim.experiments.approach import ApproachReference
    cfg=json.loads((PROJECT_ROOT/'configs/approach_v2.json').read_text())
    reference=ApproachReference([-1,-1,1.8145],np.pi/4,[11.4547,0,1.0783],1.,cfg)
    for t in reference.times[1:]:
        a,b=reference.at(t-1e-7),reference.at(t+1e-7)
        np.testing.assert_allclose(a.position,b.position,atol=1e-6,rtol=0)
        np.testing.assert_allclose(a.velocity,b.velocity,atol=1e-6,rtol=0)
        assert abs(a.yaw-b.yaw)<1e-6
    end=reference.at(reference.times[-1])
    np.testing.assert_allclose(end.velocity,[1,0,0],atol=1e-12)
    np.testing.assert_allclose(reference.at(reference.times[-1]+.1).position-end.position,[.1,0,0],atol=1e-12)


def test_approach_reference_waits_for_unpowered_ground_settling():
    import json
    from rm27_sim.experiments.approach import ApproachReference
    cfg=json.loads((PROJECT_ROOT/'configs/approach_v2.json').read_text())
    start=np.array([-1.,-1.,1.8145])
    ref=ApproachReference(start,np.pi/4,[11.4561,0,1.079],1.,cfg)
    assert ref.times[0]==cfg['ground_settle_s']
    for t in np.linspace(0,cfg['ground_settle_s'],51):
        target=ref.at(t)
        np.testing.assert_array_equal(target.position,start)
        np.testing.assert_array_equal(target.velocity,np.zeros(3))
    before=ref.at(ref.times[0]-1e-7)
    after=ref.at(ref.times[0]+1e-7)
    np.testing.assert_allclose(before.position,after.position,atol=1e-12,rtol=0)
    np.testing.assert_allclose(before.velocity,after.velocity,atol=1e-12,rtol=0)
    assert ref.at(ref.times[0]+1).position[2]>start[2]


def test_approach_launch_integrates_zero_motors_and_requires_dock_support(tmp_path):
    import json
    import xml.etree.ElementTree as ET
    import mujoco
    from rm27_sim.experiments import approach
    cfg=json.loads((PROJECT_ROOT/'configs/approach_v2.json').read_text())
    contact=json.loads((PROJECT_ROOT/'configs/impact_recovery/contact_base_v2.json').read_text())
    root=ET.parse(PROJECT_ROOT/'models/quadrotor_m1.xml').getroot()
    root.find('option').set('timestep',str(cfg['physics_dt_s']))
    world=root.find('worldbody')
    dock=world.find("geom[@name='ground']")
    dock.set('name','rmuc2027_dock_negative_xy_collision_test')
    ET.SubElement(world,'site',name=cfg['dock_site'],pos='-1 -1 0',size='.001')
    body=world.find("body[@name='quadrotor']")
    body.set('name','rm27_drone')
    body.find('freejoint').set('name','rm27_drone_free')
    # Minimal physical fixture: retain the real controller/mixer/motor dynamics,
    # with only the test bottom sphere taking part in dock contact.
    for geom in body.findall('geom'):
        geom.set('contype','0');geom.set('conaffinity','0')
    ball=contact['contact']
    ET.SubElement(body,'geom',name='approach_bottom_fixture',type='sphere',mass='0',
                  size=str(ball['radius_m']),pos=' '.join(map(str,ball['offset_body_m'])))
    for i,act in enumerate(root.find('actuator')):
        act.set('name',f'rm27_drone_motor_{i}')
    mapping={'armor_surface_center_m':[11.4561,0,1.079]}
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    result=approach.flight(model,mapping,contact,cfg,.5,tmp_path/'supported')
    assert result['passed'],result
    assert result['launch']['passed'] and result['launch']['support_force_N']>0
    assert result['liftoff_time_s']>cfg['ground_settle_s']
    assert result['restore_max_abs_error']==0
    trajectory=np.load(tmp_path/'supported/trajectory.npz')
    ground=trajectory['metrics'][:,0]<=cfg['ground_settle_s']+1e-9
    act_start=model.nq+model.nv
    np.testing.assert_array_equal(trajectory['states'][ground,act_start:],0)
    np.testing.assert_array_equal(trajectory['ctbr'][ground],0)
    first_motor=trajectory['states'][np.flatnonzero(~ground)[0],act_start:act_start+model.na]
    assert np.all(first_motor>0) and np.all(first_motor<9.81/4)
    # Remove support, leave the same initialization and production launch path:
    # free fall must be rejected before any thrust command is sent.
    gid=model.geom('rmuc2027_dock_negative_xy_collision_test').id
    model.geom_contype[gid]=model.geom_conaffinity[gid]=0
    failed=approach.flight(model,mapping,contact,cfg,.5,tmp_path/'unsupported')
    assert not failed['passed'] and failed['failure']=='GROUND_NOT_READY'
    assert not failed['launch']['passed'] and failed['liftoff_time_s'] is None
    assert failed['saturation_update_fraction'] is None
    trajectory=np.load(tmp_path/'unsupported/trajectory.npz')
    np.testing.assert_array_equal(trajectory['states'][:,act_start:],0)


def test_handoff_restores_motor_state_and_controller_memory():
    import mujoco
    from fly import QuadrotorController, ControlTarget
    from rm27_sim.experiments.approach import snapshot,restore
    model=mujoco.MjModel.from_xml_path(str(PROJECT_ROOT/'models/quadrotor_m1.xml'))
    data=mujoco.MjData(model); mujoco.mj_forward(model,data)
    a=QuadrotorController(model)
    target=ControlTarget(np.array([.1,0,1.]),np.zeros(3),0.)
    for _ in range(40):
        data.ctrl[:]=a.update(data,target).motor_thrusts
        mujoco.mj_step(model,data); mujoco.mj_forward(model,data)
    previous=np.array([9.81,.1,.2,.3])
    saved=snapshot(model,data,a,previous,123)
    b=QuadrotorController(model); other,last=restore(model,b,saved)
    np.testing.assert_array_equal(last,previous)
    np.testing.assert_array_equal(other.act,data.act)
    np.testing.assert_array_equal(other.ctrl,data.ctrl)
    assert b._vertical_error_integral==a._vertical_error_integral
    for _ in range(20):
        data.ctrl[:]=a.update(data,target).motor_thrusts
        other.ctrl[:]=b.update(other,target).motor_thrusts
        mujoco.mj_step(model,data); mujoco.mj_forward(model,data)
        mujoco.mj_step(model,other); mujoco.mj_forward(model,other)
        np.testing.assert_allclose(snapshot(model,data,a,previous,123)['integration'],
                                   snapshot(model,other,b,last,123)['integration'],atol=1e-12,rtol=0)


def test_approach_bypasses_central_structure_at_all_declared_speeds():
    import json
    from rm27_sim.experiments.approach import ApproachReference
    cfg=json.loads((PROJECT_ROOT/'configs/approach_v2.json').read_text())
    for speed in cfg['cruise_speeds_m_s']:
        reference=ApproachReference([-1.03237595,-1.1366742,1.8145],np.pi/4,
                                    [11.4547,0,1.0783],speed,cfg)
        # The central source mesh reaches +/-1.535 m; allow aircraft clearance.
        for t in np.linspace(reference.times[2],reference.times[4],301):
            p=reference.at(t).position
            assert abs(p[0])>1.65 or abs(p[1])>1.65
        for t in reference.times[1:]:
            a,b=reference.at(t-1e-7),reference.at(t+1e-7)
            np.testing.assert_allclose(a.position,b.position,atol=1e-6,rtol=0)
            np.testing.assert_allclose(a.velocity,b.velocity,atol=1e-6,rtol=0)
            assert abs(a.yaw-b.yaw)<1e-6


def test_approach_rejects_nonfinite_state_and_solver_resets():
    import mujoco
    import pytest
    from fly import SimulationSafetyError
    from rm27_sim.experiments.approach import check_integration_state
    model=mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data=mujoco.MjData(model)
    check_integration_state(data)
    data.ctrl[0]=np.nan
    with pytest.raises(SimulationSafetyError,match='non-finite'):
        check_integration_state(data)
    data.ctrl[0]=0
    data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number=1
    with pytest.raises(SimulationSafetyError,match='mjWARN_BADQACC'):
        check_integration_state(data)


def test_approach_descends_during_bypass_without_changing_horizontal_path():
    import json
    from rm27_sim.experiments.approach import ApproachReference, quintic
    cfg=json.loads((PROJECT_ROOT/'configs/approach_v2.json').read_text())
    for speed in cfg['cruise_speeds_m_s']:
        ref=ApproachReference([-1.03237595,-1.1366742,1.8145],np.pi/4,
                              [11.4547,0,1.0783],speed,cfg)
        early=ref.at((ref.times[2]+ref.times[3])/2)
        assert ref.handoff[2] < early.position[2] < cfg['takeoff_height_m']
        assert early.velocity[2] < 0
        for t in np.linspace(ref.times[2],ref.times[-2],201):
            k=min(len(ref.points)-2,np.searchsorted(ref.times,t,side='right')-1)
            p,v=quintic(ref.points[k],ref.velocities[k],ref.points[k+1],ref.velocities[k+1],
                         ref.times[k+1]-ref.times[k],t-ref.times[k])
            actual=ref.at(t)
            np.testing.assert_array_equal(actual.position[:2],p[:2])
            np.testing.assert_array_equal(actual.velocity[:2],v[:2])
            assert actual.velocity[2] <= 1e-12
        for t in ref.times[1:]:
            a,b=ref.at(t-1e-7),ref.at(t+1e-7)
            np.testing.assert_allclose(a.position,b.position,atol=1e-6,rtol=0)
            np.testing.assert_allclose(a.velocity,b.velocity,atol=1e-6,rtol=0)
        for t in [ref.times[-2],ref.times[-1]]:
            np.testing.assert_allclose(ref.at(t).position[2],ref.handoff[2],atol=1e-12)
            np.testing.assert_allclose(ref.at(t).velocity,[speed,0,0],atol=1e-12)


if __name__ == "__main__":
    unittest.main()
