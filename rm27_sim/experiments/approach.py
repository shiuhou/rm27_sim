"""Truth-guided full-field departure and continuous terminal handoff checks.

Run as python -m rm27_sim.experiments.approach --help. No RL imports/training.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from fly import ControllerParameters, ControlTarget, QuadrotorController, SimulationSafetyError
from rm27_contact_physics.teacher_interface import RateThrust, apply_proxy, project
from rm27_sim.paths import ROOT, resolve_asset


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quintic(p0, v0, p1, v1, duration, elapsed):
    """C2 segment with zero endpoint acceleration, evaluated without state writes."""
    if duration <= 0 or not np.isfinite(duration):
        raise ValueError('positive finite segment duration required')
    p0, v0, p1, v1 = map(lambda x: np.asarray(x, float), (p0, v0, p1, v1))
    s = np.clip(elapsed/duration, 0, 1)
    delta = p1-p0
    c1 = v0*duration
    c3 = 10*delta-(6*v0+4*v1)*duration
    c4 = -15*delta+(8*v0+7*v1)*duration
    c5 = 6*delta-3*(v0+v1)*duration
    return (p0+c1*s+c3*s**3+c4*s**4+c5*s**5,
            (c1+3*c3*s**2+4*c4*s**3+5*c5*s**4)/duration)


class ApproachReference:
    def __init__(self, start, yaw, armor_center, speed, cfg):
        if not 0 < speed or not np.isfinite(speed):
            raise ValueError('positive finite cruise speed required')
        start = np.asarray(start, float)
        self.speed, self.yaw = speed, yaw
        self.handoff = np.asarray(armor_center)+cfg['handoff_offset_world_m']
        self.velocity = np.array([speed, 0., 0.])
        lift = np.r_[start[:2], cfg['takeoff_height_m']]
        clearance_exit = np.asarray(cfg['clearance_exit_position_m'])
        bypass = np.asarray(cfg['bypass_position_m'])
        outbound = np.asarray(cfg['outbound_position_m'])
        pre = self.handoff-self.velocity*cfg['constant_speed_tail_s']
        departure = clearance_exit-lift
        departure_length = np.linalg.norm(departure)
        if departure_length <= 0:
            raise ValueError('clearance exit must differ from the lift position')
        departure_velocity = departure/departure_length*speed
        durations = [cfg['takeoff_duration_s'], 2*departure_length/speed,
                     (bypass[0]-clearance_exit[0])/speed,
                     (outbound[0]-bypass[0])/speed,
                     (pre[0]-outbound[0])/speed, cfg['constant_speed_tail_s']]
        if min(durations) <= 0:
            raise ValueError('handoff must lie beyond the outbound waypoint and speed tail')
        self.times = cfg['ground_settle_s'] + np.cumsum([0., *durations])
        if self.times[-1]+cfg['restore_check_s'] > cfg['maximum_episode_s']:
            raise ValueError('reference exceeds declared simulation duration')
        self.points = [start, lift, clearance_exit, bypass, outbound, pre, self.handoff]
        self.velocities = [np.zeros(3), np.zeros(3), departure_velocity,
                           self.velocity, self.velocity, self.velocity, self.velocity]

    def at(self, timestamp):
        if timestamp >= self.times[-1]:
            return ControlTarget(self.handoff+(timestamp-self.times[-1])*self.velocity,
                                 self.velocity.copy(), 0.)
        k = max(0, int(np.searchsorted(self.times, timestamp, side='right')-1))
        dt = self.times[k+1]-self.times[k]
        p, v = quintic(self.points[k], self.velocities[k], self.points[k+1], self.velocities[k+1],
                       dt, timestamp-self.times[k])
        # Descend gradually along the outside bypass, independently of horizontal
        # waypoint transitions. Finish before the unchanged constant-speed tail.
        if timestamp >= self.times[2]:
            p[2], v[2] = quintic(self.points[2][2], 0., self.handoff[2], 0.,
                                 self.times[-2]-self.times[2], timestamp-self.times[2])
        # Clear the dock radially before turning during the outside bypass.
        yaw = self.yaw if k < 2 else (float(quintic(self.yaw, 0., 0., 0., dt, timestamp-self.times[k])[0]) if k == 2 else 0.)
        return ControlTarget(p, v, yaw)


def make_controller(model, cfg):
    inertia = model.body_inertia[model.body('rm27_drone').id]
    ratio = inertia/np.asarray(cfg['attitude_reference_inertia_kg_m2'])
    base = ControllerParameters()
    params = replace(base, attitude_kp=base.attitude_kp*ratio,
                     attitude_kd=base.attitude_kd*ratio, max_torque=base.max_torque*ratio)
    return QuadrotorController(model, params, body_name='rm27_drone', joint_name='rm27_drone_free',
                               actuator_names=tuple(f'rm27_drone_motor_{i}' for i in range(4)),
                               control_dt_s=cfg['control_dt_s'])


def command(model, data, controller, reference, cfg, rate_gain):
    state = controller.read_state(data)
    out = controller.update(data, reference.at(data.time), measured_state=state)
    raw_motor = controller.inverse_allocation_matrix @ np.r_[out.total_thrust, out.body_torque]
    inertia = model.body_inertia[controller.body_id]
    action = project(out.motor_thrusts, state.angular_velocity_body, inertia,
                     controller.allocation_matrix, rate_gain)
    requested = action.body_rates_flu_rad_s.copy()
    action = RateThrust(np.clip(requested, -cfg['body_rate_command_limit_rad_s'],
                               cfg['body_rate_command_limit_rad_s']), action.collective_force_N)
    motor, saturation = apply_proxy(action, state.angular_velocity_body, inertia,
                                   controller.inverse_allocation_matrix, rate_gain,
                                   float(controller.maximum_thrusts.min()), return_saturation=True)
    data.ctrl[controller.actuator_ids] = motor
    return np.r_[action.collective_force_N, action.body_rates_flu_rad_s], bool(
        saturation or np.any(raw_motor < 0) or np.any(raw_motor > controller.maximum_thrusts)), bool(
        np.any(requested != action.body_rates_flu_rad_s))


def snapshot(model, data, controller, previous_ctbr, seed):
    kind = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, kind)); mujoco.mj_getState(model, data, state, kind)
    return dict(integration=state, vertical_integral=controller._vertical_error_integral,
                previous_ctbr=np.asarray(previous_ctbr).copy(), seed=seed)


def restore(model, controller, saved):
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, saved['integration'], mujoco.mjtState.mjSTATE_INTEGRATION)
    controller._vertical_error_integral = saved['vertical_integral']
    mujoco.mj_forward(model, data)
    return data, saved['previous_ctbr'].copy()


def check_integration_state(data):
    if not np.isfinite(data.time) or not all(np.all(np.isfinite(x)) for x in
                                          (data.qpos, data.qvel, data.qacc, data.act, data.ctrl)):
        raise SimulationSafetyError('non-finite integration state or control')
    for name in ('mjWARN_BADQPOS', 'mjWARN_BADQVEL', 'mjWARN_BADQACC', 'mjWARN_BADCTRL'):
        if data.warning[getattr(mujoco.mjtWarning, name)].number:
            raise SimulationSafetyError(f'MuJoCo numerical warning: {name}')


def compose(field, aircraft, collision_dir, contact_cfg, cfg):
    from rm27_sim.integration.field import expanded_root
    integrated = (field/'assembly_manifest.json').exists()
    if integrated and collision_dir.resolve() != field.resolve():
        raise ValueError('Integrated field must use its own collision files')
    root = expanded_root(field/'model.xml') if integrated else ET.parse(field/'model.xml').getroot()
    if not integrated:
        root.find('compiler').set('meshdir', str(field))
    root.find('option').set('timestep', str(cfg['physics_dt_s']))
    for inc in root.findall('.//include'):
        filename = inc.get('file')
        base = collision_dir if filename in ['collision_assets.xml', 'collision_geoms.xml'] else field
        inc.set('file', str(base/filename))
    drone = ET.parse(aircraft).getroot()
    for asset in drone.findall('asset/*'):
        if asset.get('file'):
            asset.set('file', str((aircraft.parent/asset.get('file')).resolve()))
    root.append(copy.deepcopy(drone.find('asset')))
    body = copy.deepcopy(drone.find("worldbody/body[@name='rm27_drone']"))
    body.set('pos', '40 0 2')
    root.find('worldbody').append(body)
    for tag in ['actuator', 'sensor', 'contact']:
        if drone.find(tag) is not None:
            root.append(copy.deepcopy(drone.find(tag)))
    contact = contact_cfg['contact']
    ET.SubElement(body, 'geom', name='approach_bottom_fixture', type='sphere',
                  pos=' '.join(map(str, contact['offset_body_m'])), size=str(contact['radius_m']),
                  mass='0', contype='1', conaffinity='1', group='3', rgba='.1 .9 .3 1')
    probe = ET.SubElement(root.find('worldbody'), 'body', name='lamp_audit_probe', pos='40 5 2', gravcomp='1')
    ET.SubElement(probe, 'freejoint', name='lamp_probe_free')
    ET.SubElement(probe, 'geom', name='lamp_probe', type='sphere', size='.005', mass='.01',
                  contype='1', conaffinity='1', group='5', rgba='0 0 0 0')
    return ET.tostring(root, encoding='unicode')


def audit_surfaces(model, data, mapping, cfg):
    alpha = model.geom_rgba[:, 3].copy(); model.geom_rgba[:, 3] = 1
    masks = [np.array(x, np.uint8) for x in ([0,0,1,0,0,0], [0,0,0,1,0,0])]
    center = np.asarray(mapping['armor_surface_center_m'])
    normal = np.asarray(mapping['armor_normal'])
    slope, across = map(np.asarray, (mapping['slope_axis'], mapping['across_axis']))
    half = mapping['contact_region_halfsize_slope_across_m']
    records = {}
    def ray(origin, direction, mask):
        gid=np.array([-1], np.int32)
        distance=mujoco.mj_ray(model, data, origin, direction, mask, 1, -1, gid)
        return float(distance), model.geom(int(gid[0])).name if gid[0]>=0 else None
    try:
        for label in ['plate', 'lamp']:
            n = normal if label == 'plate' else np.array([-.968,0.,.25])
            n=n/np.linalg.norm(n)
            c = center if label == 'plate' else np.asarray(mapping['marker_center_m'])
            u = slope if label == 'plate' else np.cross([0.,1.,0.],n)
            v = across if label == 'plate' else np.array([0.,1.,0.])
            widths = half if label == 'plate' else [.018,.018]
            hits=[]
            for a in np.linspace(-widths[0],widths[0],21):
                for b in np.linspace(-widths[1],widths[1],21):
                    if label=='lamp' and a*a+b*b>.018**2:
                        continue
                    origin=c+a*u+b*v+.15*n
                    vd, vg=ray(origin,-n,masks[0]); cd,cg=ray(origin,-n,masks[1])
                    source_ok=vg==('visual_115' if label=='plate' else 'visual_116')
                    collision_ok=(cg in mapping['registered_contact_geoms'] if label=='plate'
                                  else bool(cg and cg.startswith('visual_116_detail_')))
                    error=cd-vd if vd>=0 and cd>=0 else None
                    passed=source_ok and collision_ok and error is not None and abs(error)<=cfg[label+'_ray_tolerance_m']
                    hits.append(dict(offset=[float(a),float(b)],visual=vg,collision=cg,error_m=error,passed=bool(passed)))
            records[label]=dict(samples=hits,passed=all(h['passed'] for h in hits))
        # A free 5 mm sphere approaches the actual green lens, independently of aircraft geometry.
        j=model.joint('lamp_probe_free').id
        q=int(model.jnt_qposadr[j]); v=int(model.jnt_dofadr[j])
        n=np.array([-.968,0.,.25]); n/=np.linalg.norm(n)
        c=np.asarray(mapping['marker_center_m']); origin=c+.15*n
        distance, name=ray(origin,-n,masks[0]); target=origin-distance*n
        data.qpos[q:q+3]=target+.03*n; data.qvel[v:v+3]=-n
        mujoco.mj_forward(model,data)
        initial_clear=data.ncon==0; contacts=[]
        probe_id=model.geom('lamp_probe').id
        for _ in range(80):
            mujoco.mj_step(model,data)
            for k,con in enumerate(data.contact):
                if probe_id in con.geom:
                    other=int(con.geom[1] if con.geom[0]==probe_id else con.geom[0])
                    force=np.zeros(6); mujoco.mj_contactForce(model,data,k,force)
                    contacts.append(dict(geom=model.geom(other).name,force_N=float(force[0])))
            if contacts:
                break
        records['lamp_contact']=dict(initial_clear=initial_clear,contacts=contacts,passed=bool(
            initial_clear and contacts and all(c['geom'].startswith('visual_116_detail_') for c in contacts)
            and any(c['force_N']>0 for c in contacts)))
    finally:
        model.geom_rgba[:,3]=alpha
        mujoco.mj_resetData(model,data); mujoco.mj_forward(model,data)
    return records


def initialize_flight(model, contact_cfg, cfg):
    """Initialize only the named aircraft; the rail stays at its neutral state."""
    controller=make_controller(model,cfg)
    data=mujoco.MjData(model); mujoco.mj_forward(model,data)
    dock=model.site(cfg['dock_site']).id
    dock_rotation=data.site_xmat[dock].reshape(3,3)
    yaw=float(np.arctan2(dock_rotation[1,0],dock_rotation[0,0]))
    contact=contact_cfg['contact']
    start=data.site_xpos[dock]+[0,0,contact['radius_m']-contact['offset_body_m'][2]+.001]
    qa = controller.qpos_address
    data.qpos[qa:qa+3]=start; data.qpos[qa+3:qa+7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
    # Start with MuJoCo's zero actuator state. The ground phase and motor
    # spin-up are integrated below, never replaced with hover-force preload.
    mujoco.mj_forward(model,data)
    check_integration_state(data)
    for con in data.contact:
        if controller.body_id in model.geom_bodyid[np.asarray(con.geom)]:
            raise SimulationSafetyError('initial aircraft overlap: '+str(
                [model.geom(int(g)).name for g in con.geom]))
    return controller, data, start, yaw


def flight(model, mapping, contact_cfg, cfg, speed, output):
    output.mkdir()
    controller, data, start, yaw = initialize_flight(model, contact_cfg, cfg)
    reference=ApproachReference(start,yaw,mapping['armor_surface_center_m'],speed,cfg)
    c=contact_cfg['controller']; rate_gain=2*c['attitude_damping']*c['attitude_frequency_rad_s']
    period=round(cfg['control_dt_s']/cfg['physics_dt_s'])
    if not np.isclose(period*cfg['physics_dt_s'],cfg['control_dt_s']):
        raise ValueError('control timestep must be an integer multiple of physics timestep')
    ground_steps=round(cfg['ground_settle_s']/cfg['physics_dt_s'])
    if ground_steps < period or ground_steps % period or not np.isclose(
            ground_steps*cfg['physics_dt_s'],cfg['ground_settle_s']):
        raise ValueError('ground settling must span a positive integer number of control periods')
    steps=int(np.ceil(reference.times[-1]/cfg['physics_dt_s']/period))*period
    rows=[]; states=[]; actions=[]; saturated=0; clipped=0; updates=0
    previous=np.zeros(4)
    reason=None; released=False; max_tilt=0.; max_rate=0.; bad_contacts=[]
    launch=dict(motor_activation_initial=data.act.tolist(),
                motor_control_initial=data.ctrl[controller.actuator_ids].tolist(),
                ground_settle_s=cfg['ground_settle_s'],passed=False,
                support='Engineering bottom sphere on the native dock; not four-foot support.')
    dock_support_force=0.; liftoff_time=None
    for step in range(steps):
        if step==ground_steps:
            state=controller.read_state(data)
            ground_tilt=float(np.degrees(np.arccos(np.clip(state.rotation_body_to_world[2,2],-1,1))))
            ground_speed=float(np.linalg.norm(state.velocity_world))
            ground_rate=float(np.linalg.norm(state.angular_velocity_body))
            ready=bool(dock_support_force>0 and ground_speed<=cfg['ground_max_speed_m_s']
                       and ground_rate<=cfg['ground_max_body_rate_rad_s']
                       and ground_tilt<=cfg['ground_max_tilt_deg'])
            launch.update(passed=ready,position_world_m=state.position.tolist(),
                          speed_m_s=ground_speed,body_rate_rad_s=ground_rate,tilt_deg=ground_tilt,
                          support_force_N=dock_support_force,check_time_s=float(data.time))
            if not ready:
                reason='GROUND_NOT_READY'
                break
        if step>=ground_steps and step%period==0:
            previous,sat,clip=command(model,data,controller,reference,cfg,rate_gain)
            saturated+=sat; clipped+=clip; updates+=1
        mujoco.mj_step(model,data)
        check_integration_state(data)
        dock_support_force=0.
        for k,con in enumerate(data.contact):
            a,b=map(int,con.geom)
            if controller.body_id not in (model.geom_bodyid[a],model.geom_bodyid[b]):
                continue
            names=[model.geom(a).name,model.geom(b).name]
            departure_contact=(not released and 'approach_bottom_fixture' in names
                               and any(x.startswith('rmuc2027_dock_negative_xy_collision') for x in names))
            if departure_contact:
                force=np.zeros(6); mujoco.mj_contactForce(model,data,k,force)
                dock_support_force+=float(force[0])
            else:
                bad_contacts.append(dict(time_s=float(data.time),geoms=names)); reason='AIRCRAFT_CONTACT'
        mujoco.mj_forward(model,data)
        state=controller.read_state(data)
        if not released and state.position[2]>start[2]+.03:
            released=True; liftoff_time=float(data.time)
        tilt=float(np.degrees(np.arccos(np.clip(state.rotation_body_to_world[2,2],-1,1))))
        rate=float(np.linalg.norm(state.angular_velocity_body))
        max_tilt=max(max_tilt,tilt); max_rate=max(max_rate,rate)
        if tilt>cfg['maximum_tilt_deg']: reason=reason or 'EXCESSIVE_TILT'
        if rate>cfg['maximum_body_rate_rad_s']: reason=reason or 'BODY_RATE_LIMIT'
        if step%period==period-1 or reason:
            target=reference.at(data.time)
            rows.append([float(data.time),float(np.linalg.norm(state.position-target.position)),
                         float(np.linalg.norm(state.velocity_world-target.velocity)),tilt,rate])
            states.append(np.r_[data.qpos.copy(),data.qvel.copy(),data.act.copy(),data.ctrl.copy()])
            actions.append(previous.copy())
        if reason: break
    rows=np.array(rows)
    tail=rows[rows[:,0]>=reference.times[-1]-cfg['handoff_window_s']]
    handoff=bool(reason is None and launch['passed'] and released and len(tail)
                 and np.all(tail[:,1]<=cfg['handoff_position_error_m'])
                 and np.all(tail[:,2]<=cfg['handoff_velocity_error_m_s'])
                 and np.all(tail[:,3]<=cfg['handoff_tilt_deg']) and np.all(tail[:,4]<=cfg['handoff_body_rate_rad_s']))
    saved=snapshot(model,data,controller,previous,cfg['seed'])
    stop_state=controller.read_state(data)
    replay_error=None
    if handoff:
        second=make_controller(model,cfg); restored,restored_ctbr=restore(model,second,saved)
        replay_error=float(np.max(abs(restored_ctbr-previous)))
        for step in range(round(cfg['restore_check_s']/cfg['physics_dt_s'])):
            if step%period==0:
                a,*_=command(model,data,controller,reference,cfg,rate_gain)
                b,*_=command(model,restored,second,reference,cfg,rate_gain)
                replay_error=max(replay_error,float(np.max(abs(a-b))))
            mujoco.mj_step(model,data); mujoco.mj_forward(model,data)
            mujoco.mj_step(model,restored); mujoco.mj_forward(model,restored)
            check_integration_state(data); check_integration_state(restored)
            s1=snapshot(model,data,controller,a,cfg['seed']); s2=snapshot(model,restored,second,b,cfg['seed'])
            replay_error=max(replay_error,float(np.max(abs(s1['integration']-s2['integration']))),
                             abs(s1['vertical_integral']-s2['vertical_integral']))
    np.savez_compressed(output/'trajectory.npz', metrics=rows, states=np.array(states),ctbr=np.array(actions),
                        integration_at_stop=saved['integration'],previous_ctbr=saved['previous_ctbr'],
                        vertical_integral=saved['vertical_integral'],seed=saved['seed'])
    result=dict(speed_m_s=speed,seed=cfg['seed'],duration_s=float(rows[-1,0]),reference_times_s=reference.times.tolist(),
                launch=launch,liftoff_time_s=liftoff_time,start_position_world_m=start.tolist(),
                stop_position_world_m=stop_state.position.tolist(),stop_velocity_world_m_s=stop_state.velocity_world.tolist(),
                handoff_position_world_m=reference.handoff.tolist(),passed=bool(handoff and replay_error<=cfg['restore_absolute_tolerance']),
                failure=reason or ('HANDOFF_WINDOW' if not handoff else
                                  ('RESTORE_DIVERGENCE' if replay_error>cfg['restore_absolute_tolerance'] else None)),
                handoff_window_passed=handoff,state_is_handoff=handoff,
                finite_state_passed=True,
                max_tilt_deg=max_tilt,max_body_rate_rad_s=max_rate,contacts=bad_contacts,
                saturation_update_fraction=saturated/updates if updates else None,
                rate_clip_update_fraction=clipped/updates if updates else None,
                saturation_time_s=saturated*cfg['control_dt_s'],
                tail_max_errors=tail[:,1:].max(0).tolist() if len(tail) else None,restore_max_abs_error=replay_error,
                controller_integral_at_handoff=saved['vertical_integral'],trajectory_sha256=sha(output/'trajectory.npz'),
                trajectory_layout=dict(states='qpos(nq),qvel(nv),act(na),ctrl(nu)',nq=model.nq,nv=model.nv,na=model.na,nu=model.nu),
                rng='deterministic, no random draws; seed metadata preserved')
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=resolve_asset('components/rm_mjcf'))
    parser.add_argument('--collision-dir',type=Path,help='Explicit legacy collision override; requires manifest and target mapping')
    parser.add_argument('--collision-manifest',type=Path,
                        help='Manifest whose output hashes match the supplied collision directory')
    parser.add_argument('--target-mapping',type=Path)
    parser.add_argument('--contact-config',type=Path,default=ROOT/'configs/impact_recovery/contact_base_v2.json')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/approach_v2.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text()); contact=json.loads(args.contact_config.read_text())
    aircraft=args.assets/'rm27_drone_mjcf/dynamic/model.xml'
    legacy = args.collision_dir is not None or args.collision_manifest is not None
    if legacy:
        if not all([args.collision_dir, args.collision_manifest, args.target_mapping]):
            parser.error('Legacy mode requires --collision-dir, --collision-manifest and --target-mapping')
        mapping=json.loads(args.target_mapping.read_text()); field=args.assets/'rmuc2027_battlefield_mjcf'
        aircraft=args.assets/'rm27_drone_mjcf/dynamic/model.xml'
        manifest=json.loads(args.collision_manifest.read_text())
        for filename,digest in manifest['outputs'].items():
            if sha(args.collision_dir/filename)!=digest: raise ValueError('generated collision hash mismatch')
        for source in manifest['sources']:
            if sha(field/'assets'/f"{source['source']}.msh")!=source['sha256']: raise ValueError('collision source changed')
        policy=field/'collision_details.json'
        if sha(policy)!=manifest['detail_policy_sha256']:
            raise ValueError('collision detail policy changed')
        for name,digest in mapping['input_hashes'].items():
            if name.startswith('rmuc2027_battlefield_mjcf/assets/visual_') and sha(args.assets/name)!=digest:
                raise ValueError('target visual source changed; repeat target measurement')
        files=set(field.glob('*.xml'))-{field/'collision_assets.xml',field/'collision_geoms.xml'}
        files.update(p for p in (field/'assets').rglob('*') if p.is_file())
        files.update(p for p in aircraft.parent.parent.rglob('*') if p.is_file())
        files.update(args.collision_dir/name for name in manifest['outputs'])
        files.update([args.config,args.contact_config,args.target_mapping,args.collision_manifest,policy,
                      Path(__file__),ROOT/'fly.py',ROOT/'rm27_sim/paths.py'])
    else:
        from rm27_sim.integration.field import current_field, CONFIG as FIELD_CONFIG
        path, _, manifest = current_field(args.assets)
        field = path.parent
        args.collision_dir = field
        args.target_mapping = args.target_mapping or ROOT/'configs/base_target.json'
        mapping=json.loads(args.target_mapping.read_text())
        if mapping.get('field_sha256') != sha(path):
            raise ValueError('Target mapping does not match the current field')
        files={field/name for name in manifest['runtime_hashes']}
        files.update(p for p in aircraft.parent.parent.rglob('*') if p.is_file())
        files.update([field/'assembly_manifest.json', FIELD_CONFIG, args.config,
                      args.contact_config, args.target_mapping, Path(__file__), ROOT/'fly.py',
                      ROOT/'rm27_sim/paths.py', ROOT/'rm27_sim/integration/field.py'])
    import rm27_contact_physics.teacher_interface as proxy_module
    files.add(Path(proxy_module.__file__))
    hashes={str(p):sha(p) for p in sorted(files)}
    args.output.mkdir(parents=True,exist_ok=False)
    xml=compose(field,aircraft,args.collision_dir,contact,cfg)
    (args.output/'scene.xml').write_text(xml)
    print('Compiling full field with reviewed collision detail and drone_v2',flush=True)
    start=time.monotonic(); model=mujoco.MjModel.from_xml_string(xml)
    print(f'Compiled in {time.monotonic()-start:.1f}s',flush=True)
    data=mujoco.MjData(model); mujoco.mj_forward(model,data)
    audit=audit_surfaces(model,data,mapping,cfg)
    geometry_pass=all(x['passed'] for x in audit.values())
    print('Geometry/contact gate',geometry_pass,flush=True)
    results=[]
    if geometry_pass:
        for speed in cfg['cruise_speeds_m_s']:
            destination=args.output/f'speed_{speed:g}'
            try:
                r=flight(model,mapping,contact,cfg,speed,destination)
            except (SimulationSafetyError, ValueError) as error:
                r=dict(speed_m_s=speed,passed=False,failure='ENGINEERING_ERROR',
                       error=f'{type(error).__name__}: {error}',handoff_window_passed=False,
                       state_is_handoff=False,restore_max_abs_error=None)
                destination.mkdir(exist_ok=True)
                (destination/'result.json').write_text(json.dumps(r,indent=2)+'\n')
            results.append(r);print(json.dumps(r),flush=True)
    unchanged=all(sha(p)==digest for p,digest in hashes.items())
    import os
    import platform
    import subprocess
    git=lambda *args: subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
    summary=dict(config=cfg,contact_configuration=contact['contact'],input_hashes=hashes,
                 inputs_unchanged=unchanged,image_id=os.environ.get('CONTACT_RL_IMAGE_ID'),mujoco_version=mujoco.__version__,
                 python_version=platform.python_version(),numpy_version=np.__version__,
                 git_head=git('rev-parse','HEAD'),git_status=git('status','--short'),
                 scene_sha256=sha(args.output/'scene.xml'),surface_audit=audit,flights=results,
                 passed=bool(geometry_pass and unchanged and results and all(r['passed'] for r in results)),
                 limitations=['Truth baseline, uncalibrated dynamics, no RL or terminal contact maneuver.',
                              'Collision checks sampled each 1 ms; not a continuous swept-volume proof.',
                              'Only three declared nominal speeds; not a certified speed envelope.',
                              'Bottom sphere is an engineering fixture absent from raw aircraft CAD; dock support is on this sphere, not four feet.',
                              'Zero-force settling and motor spin-up are simulated; no firmware arming or calibrated motor model.'])
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if not summary['passed']: raise SystemExit(1)


if __name__=='__main__':
    main()
