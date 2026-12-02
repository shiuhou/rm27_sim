"""Current field selection and independent vehicle/rail controls."""
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from rm27_sim.integration.field import current_field, expanded_root
from rm27_sim.paths import ROOT


def test_manifest_and_every_runtime_file_are_verified(tmp_path):
    field=tmp_path/'field';field.mkdir()
    (field/'model.xml').write_text('<mujoco/>')
    manifest=field/'assembly_manifest.json'
    manifest.write_text(json.dumps({'runtime_hashes':{'model.xml':hashlib.sha256((field/'model.xml').read_bytes()).hexdigest()}}))
    cfg=tmp_path/'field.json'
    cfg.write_text(json.dumps({'path':str(field/'model.xml'), 'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest()}))
    assert current_field(config=cfg)[0]==field/'model.xml'
    (field/'model.xml').write_text('<mujoco model="changed"/>')
    with pytest.raises(ValueError,match='asset changed'):
        current_field(config=cfg)
    manifest.write_text('{}')
    with pytest.raises(ValueError,match='manifest changed'):
        current_field(config=cfg)


def test_included_resources_survive_output_relocation(tmp_path):
    src=tmp_path/'source';src.mkdir()
    (src/'mesh.obj').write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n')
    (src/'asset.xml').write_text('<mujocoinclude><asset><mesh name="tetra" file="mesh.obj"/></asset></mujocoinclude>')
    (src/'model.xml').write_text('<mujoco><include file="asset.xml"/><worldbody><geom type="mesh" mesh="tetra"/></worldbody></mujoco>')
    root=expanded_root(src/'model.xml')
    out=tmp_path/'elsewhere';out.mkdir()
    ET.ElementTree(root).write(out/'scene.xml')
    assert mujoco.MjModel.from_xml_path(str(out/'scene.xml')).ngeom==1


def test_controller_preserves_extra_actuator_and_named_rotor_order():
    from fly import QuadrotorController, step_controller, make_command
    root=ET.parse(ROOT/'models/quadrotor.xml').getroot()
    extra=ET.Element('body',name='rail',pos='0 0 20')
    ET.SubElement(extra,'joint',name='rail_joint',type='slide',range='-.3 .3')
    ET.SubElement(extra,'geom',type='sphere',size='.01',mass='1',contype='0',conaffinity='0')
    root.find('worldbody').insert(0,extra)
    root.find('actuator').insert(0,ET.Element('position',name='rail_drive',joint='rail_joint',kp='100',ctrlrange='-.3 .3'))
    m=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    c=QuadrotorController(m)
    assert c.qpos_address==1
    np.testing.assert_array_equal(c.actuator_ids,[1,2,3,4])
    d.ctrl[0]=.123
    step_controller(m,d,c,make_command(c.read_state(d).position,target_height=1.2))
    assert d.ctrl[0]==.123
    assert np.isfinite(d.qpos).all()


@pytest.fixture
def tiny_development(tmp_path):
    """A real four-aircraft scene with the same independent rail contract."""
    root=ET.fromstring('<mujoco><option timestep=".002"/><worldbody><body name="blue_base" pos="4 0 1"><joint name="blue_base_slide" type="slide" range="-.3 .3"/><geom name="field_rail" type="sphere" size=".02" mass="1" group="4"/></body><body name="test_dock" pos="0 0 .2"/></worldbody><actuator><position name="blue_base_drive" joint="blue_base_slide" kp="100" ctrlrange="-.3 .3"/></actuator></mujoco>')
    dock=root.find("worldbody/body[@name='test_dock']")
    for index,(x,y) in enumerate(((-.3,-.3),(-.3,.3),(.3,-.3),(.3,.3)),1):
        ET.SubElement(dock,'site',name=f'test_dock_slot_{index}',pos=f'{x} {y} .1')
    source=tmp_path/'field';source.mkdir()
    model=source/'model.xml';ET.ElementTree(root).write(model)
    digest=hashlib.sha256(model.read_bytes()).hexdigest()
    manifest=source/'assembly_manifest.json'
    manifest.write_text(json.dumps({'runtime_hashes':{'model.xml':digest}}))
    config=tmp_path/'field.json'
    config.write_text(json.dumps(dict(path=str(model),source_commit='fixture',
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())))
    cfg=dict(field={'config':str(config)},dock=dict(existing_body='test_dock',placement_note='fixture'))
    drone=json.loads((ROOT/'configs/drone.json').read_text())
    drone['com_height_above_bottom_m_assumed']=.02
    return cfg,drone,model,digest


def test_passive_camera_compilation_and_binary_microplant(tiny_development,tmp_path):
    from rm27_sim.integration.field import compose_development
    from rm27_sim.simulation.micro_plant import MicroPlant
    cfg,drone,source,digest=tiny_development
    default=tmp_path/'default'
    result=compose_development(cfg,drone,default)
    assert 'compiled_model' not in result and not (default/'scene.mjb').exists()
    original=mujoco.MjModel.from_xml_path(str(default/'scene.xml'))
    camera=dict(body='drone_1',name='onboard',pos='.04 0 .01',xyaxes='0 -1 0 0 0 1',fovy='70')
    output=tmp_path/'camera'
    result=compose_development(cfg,drone,output,camera=camera,save_compiled=True)
    assert camera['body']=='drone_1'
    assert result['compiled_model']==str(output/'scene.mjb')
    assert result['compiled_model_sha256']==hashlib.sha256((output/'scene.mjb').read_bytes()).hexdigest()
    assert result['mujoco_version']==mujoco.__version__
    assert json.loads((output/'audit.json').read_text())==result
    assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
    plant=MicroPlant(output/'scene.mjb')
    model=plant.model
    assert model.camera('onboard').id>=0
    assert model.cam_bodyid[model.camera('onboard').id]==plant.body
    np.testing.assert_allclose(model.cam_pos[model.camera('onboard').id],[.04,0,.01])
    aircraft=np.isin(model.geom_bodyid,[model.body(f'drone_{i}').id for i in range(1,5)])
    assert np.all(model.geom_group[aircraft]==5)
    assert model.geom_group[model.geom('field_rail').id]==4
    np.testing.assert_array_equal(model.geom_contype,original.geom_contype)
    np.testing.assert_array_equal(model.geom_conaffinity,original.geom_conaffinity)
    np.testing.assert_array_equal(model.geom_size,original.geom_size)
    assert (model.nq,model.nv,model.nu)==(29,25,17)
    plant.data.ctrl[:]=.123
    plant.step_normalized([.1,.2,.3,.4])
    np.testing.assert_allclose(plant.data.ctrl[plant.motors],plant.maximum*[.1,.2,.3,.4])
    inactive=np.setdiff1d(plant.all_motors,plant.motors)
    np.testing.assert_array_equal(plant.data.ctrl[inactive],0)
    assert plant.data.ctrl[model.actuator('blue_base_drive').id]==.123
    assert plant.data.time==pytest.approx(.002)
    plant.step([1100,1200,1300,1400])
    np.testing.assert_allclose(plant.data.ctrl[plant.motors],plant.maximum*[.3,.1,.4,.2])
    assert plant.data.ctrl[model.actuator('blue_base_drive').id]==.123
    for bad in ([0,0,0], [0,0,0,0,0], [np.nan,0,0,0], [-.01,0,0,0], [1.01,0,0,0]):
        before=(plant.data.time,plant.data.ctrl.copy(),plant.data.qpos.copy())
        with pytest.raises(ValueError,match='four finite motor'):
            plant.step_normalized(bad)
        assert plant.data.time==before[0]
        np.testing.assert_array_equal(plant.data.ctrl,before[1])
        np.testing.assert_array_equal(plant.data.qpos,before[2])


def test_camera_rejects_nonvehicle_body_and_invalid_binary(tiny_development,tmp_path):
    from rm27_sim.integration.field import compose_development
    from rm27_sim.simulation.micro_plant import MicroPlant
    cfg,drone,_,_=tiny_development
    output=tmp_path/'invalid-camera'
    with pytest.raises(ValueError,match='composed vehicle'):
        compose_development(cfg,drone,output,camera=dict(body='rm27_dock',name='bad'))
    assert not output.exists()
    binary=tmp_path/'invalid.mjb';binary.write_bytes(b'not a MuJoCo binary')
    with pytest.raises(ValueError):
        MicroPlant(binary)


@pytest.fixture(scope='module')
def development():
    path=os.environ.get('RM27_CURRENT_FIELD_SCENE')
    if not path:
        pytest.skip('Set RM27_CURRENT_FIELD_SCENE for full development composition checks')
    loader=(mujoco.MjModel.from_binary_path if Path(path).suffix.lower()=='.mjb'
            else mujoco.MjModel.from_xml_path)
    return Path(path),loader(path)


def test_composition_keeps_field_poses_and_hold_center(development):
    _,m=development
    field,_,_=current_field()
    original=mujoco.MjModel.from_xml_path(str(field))
    a=mujoco.MjData(original);b=mujoco.MjData(m)
    mujoco.mj_forward(original,a);mujoco.mj_forward(m,b)
    names=[original.geom(i).name for i in range(original.ngeom)]
    ids=[m.geom(name).id for name in names]
    np.testing.assert_allclose(b.geom_xpos[ids],a.geom_xpos,atol=1e-10)
    np.testing.assert_array_equal(m.geom_contype[ids],original.geom_contype)
    assert m.nq==29 and m.nu==17 and b.ncon==0
    mujoco.mj_step(m,b,nstep=100)
    assert abs(b.qpos[m.jnt_qposadr[m.joint('blue_base_slide').id]])<1e-9


def test_microplant_does_not_overwrite_rail(development):
    from rm27_sim.simulation.micro_plant import MicroPlant
    path,_=development
    plant=MicroPlant(path)
    drive=plant.model.actuator('blue_base_drive').id
    plant.data.ctrl[drive]=.1
    plant.step([1000]*4)
    assert plant.data.ctrl[drive]==.1
    assert plant.qa==1
    plant.reset()
    assert plant.data.ctrl[drive]==0


def test_native_target_sites_follow_lamp_without_duplicate_collision(development):
    from rm27_sim.integration.base_target import add
    path,m=development
    root=expanded_root(path)
    cfg=json.loads((ROOT/'configs/base_target.json').read_text())
    add(root,cfg)
    result=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    assert result.ngeom==m.ngeom and result.nu==m.nu
    d=mujoco.MjData(result)
    d.qpos[result.jnt_qposadr[result.joint('blue_base_slide').id]]=.1
    mujoco.mj_forward(result,d)
    np.testing.assert_allclose(d.site_xpos[result.site('rm27_base_marker_center').id],np.array(cfg['marker_center_m'])+[0,-.1,0])
    np.testing.assert_allclose(d.site_xpos[result.site('rm27_base_armor_center').id],cfg['armor_surface_center_m'])


def test_current_approach_geometry_controls_and_initial_joint_addresses(development,tmp_path):
    from rm27_sim.experiments import approach
    from rm27_sim.paths import resolve_asset
    field=current_field()[0].parent
    cfg=json.loads((ROOT/'configs/approach_v2.json').read_text())
    contact=json.loads((ROOT/'configs/impact_recovery/contact_base_v2.json').read_text())
    mapping=json.loads((ROOT/'configs/base_target.json').read_text())
    xml=approach.compose(field,resolve_asset('components/rm_mjcf/rm27_drone_mjcf/dynamic/model.xml'),field,contact,cfg)
    model=mujoco.MjModel.from_xml_string(xml)
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    audit=approach.audit_surfaces(model,data,mapping,cfg)
    assert all(row['passed'] for row in audit.values())
    controller,data,start,yaw=approach.initialize_flight(model,contact,cfg)
    ref=approach.ApproachReference(start,yaw,mapping['armor_surface_center_m'],.5,cfg)
    aid=model.actuator('blue_base_drive').id
    q=model.jnt_qposadr[model.joint('blue_base_slide').id]
    assert data.ctrl[aid]==0 and data.qpos[q]==0
    assert controller.qpos_address==1
    np.testing.assert_allclose(data.qpos[controller.qpos_address:controller.qpos_address+3],start)
    np.testing.assert_array_equal(data.act,np.zeros(model.na))
    np.testing.assert_array_equal(data.ctrl[controller.actuator_ids],np.zeros(4))
    for _ in range(round(cfg['ground_settle_s']/model.opt.timestep)):
        mujoco.mj_step(model,data)
    forces=[]
    for k,con in enumerate(data.contact):
        if model.geom('approach_bottom_fixture').id in con.geom:
            force=np.zeros(6);mujoco.mj_contactForce(model,data,k,force)
            forces.append(force[0])
    assert sum(forces)==pytest.approx(controller.mass*9.81,rel=1e-6)
    mujoco.mj_forward(model,data)
    assert np.linalg.norm(controller.read_state(data).velocity_world)<cfg['ground_max_speed_m_s']
    np.testing.assert_array_equal(data.act,np.zeros(model.na))
    data.ctrl[aid]=.123
    approach.command(model,data,controller,ref,cfg,20.)
    assert data.ctrl[aid]==.123
    data.ctrl[aid]=0
    for _ in range(10):
        approach.command(model,data,controller,ref,cfg,20.)
        mujoco.mj_step(model,data);mujoco.mj_forward(model,data)
    assert abs(data.qpos[q])<1e-12
    assert np.isfinite(data.qpos).all()


@pytest.fixture
def tiny_field_subset(tmp_path):
    """Native geometry, a rail, and relocated include assets without full-field compilation."""
    source=tmp_path/'subset-source';source.mkdir()
    vertices=np.asarray([[0,0,0],[.1,0,0],[0,.1,0],[0,0,.1]],dtype='<f4')
    faces=np.asarray([[0,2,1],[0,1,3],[0,3,2],[1,2,3]],dtype='<i4')
    (source/'tetra.msh').write_bytes(
        np.asarray([4,0,0,4],dtype='<i4').tobytes()+vertices.tobytes()+faces.tobytes())
    (source/'asset.xml').write_text('''<mujocoinclude><asset>
      <mesh name="retained_mesh" file="tetra.msh" maxhullvert="4"/>
      <mesh name="unused_mesh" file="tetra.msh"/>
      <texture name="retained_texture" type="2d" builtin="checker" width="8" height="8"/>
      <texture name="unused_texture" type="2d" builtin="checker" width="8" height="8"/>
      <material name="retained_material" texture="retained_texture" rgba=".2 .4 .6 1"/>
      <material name="unused_material" texture="unused_texture"/>
      </asset></mujocoinclude>''')
    model=source/'model.xml'
    model.write_text('''<mujoco><compiler angle="radian" fusestatic="false" autolimits="true"/>
      <option timestep=".002" gravity="0 0 0"/>
      <default><default class="visual"><geom contype="0" conaffinity="0" group="2"/></default>
        <default class="collision"><geom contype="2" conaffinity="4" group="3"
          friction=".7 .02 .003" solref=".03 1" solimp=".8 .95 .002"/></default></default>
      <include file="asset.xml"/><worldbody>
      <geom name="whole_visual" type="mesh" mesh="retained_mesh" material="retained_material"
        pos="2 0 1" quat=".9238795325 0 0 .3826834324" class="visual"/>
      <geom name="discard_visual" type="box" size=".1 .1 .1" pos="8 0 1" class="visual"/>
      <body name="native_parking" pos="-2 1 .4" quat=".9238795325 0 0 .3826834324">
        <geom name="parking_support" type="box" pos="0 0 .2" size=".2 .15 .2" class="collision"/>
        <site name="parking_slot" pos=".1 -.1 .4" size=".01"/>
        <body name="parking_nested" pos=".1 .2 .4" quat=".9238795325 .3826834324 0 0">
          <geom name="nested_mesh" type="mesh" mesh="retained_mesh" pos="0 0 .3" class="collision"/>
        </body></body>
      <body name="native_rail" pos="3 0 1" quat=".9238795325 0 0 .3826834324">
        <joint name="native_slide" type="slide" axis="0 1 0" range="-.3 .3" damping="1"/>
        <geom name="rail_carriage" type="capsule" size=".1 .2" mass="1" class="collision"/>
      </body>
      <body name="spatial_surfaces" pos="0 .4 .1" quat=".9238795325 0 0 .3826834324">
        <geom name="inside_surface" type="mesh" mesh="retained_mesh" pos="0 0 .2" class="collision"/>
        <geom name="crossing_surface" type="box" pos=".8 0 .2" size=".2 .2 .2" class="collision"/>
        <geom name="outside_surface" type="box" pos="4 0 .2" size=".1 .1 .1" class="collision"/>
      </body></worldbody>
      <actuator><position name="native_drive" joint="native_slide" kp="100" ctrlrange="-.3 .3"/></actuator>
      <contact><exclude body1="native_rail" body2="native_parking"/></contact></mujoco>''')
    root=expanded_root(model)
    config=dict(field_config='fixture',visual_geoms=['whole_visual'],
                whole_bodies=['native_parking','native_rail'],spatial_bodies=['spatial_surfaces'],
                regions=[[[-1.,-1.,-1.],[1.,1.,1.]]],floor_z_m=-.31)
    return root,config,source


def test_field_subset_preserves_native_geometry_and_asset_dependencies(tiny_field_subset,tmp_path):
    from rm27_sim.integration.field_subset import select_subset
    root,config,source=tiny_field_subset
    source_xml=ET.tostring(root)
    source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    legacy=ROOT/'configs/isolated_scene.json'
    legacy_hash=hashlib.sha256(legacy.read_bytes()).hexdigest()
    selected,_=select_subset(root,config)
    assert selected is not root and ET.tostring(root)==source_xml
    assert {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}==source_files
    assert hashlib.sha256(legacy.read_bytes()).hexdigest()==legacy_hash
    for body in ('native_parking','native_rail'):
        assert ET.tostring(selected.find(f"worldbody/body[@name='{body}']"))==ET.tostring(root.find(f"worldbody/body[@name='{body}']"))
    assert selected.find("worldbody/body[@name='spatial_surfaces']/geom[@name='inside_surface']") is not None
    assert selected.find("worldbody/body[@name='spatial_surfaces']/geom[@name='crossing_surface']") is None
    assert selected.find("worldbody/body[@name='spatial_surfaces']/geom[@name='outside_surface']") is None
    assert selected.find("worldbody/geom[@name='discard_visual']") is None
    assets={item.get('name') for asset in selected.findall('asset') for item in asset}
    assert {'retained_mesh','retained_material','retained_texture'}<=assets
    assert not {'unused_mesh','unused_material','unused_texture'}&assets
    # Compile elsewhere through the production resource-expansion path, then
    # compare the actual native coordinates and contact properties by name.
    output=tmp_path/'relocated';output.mkdir()
    ET.ElementTree(selected).write(output/'scene.xml',encoding='unicode')
    original=mujoco.MjModel.from_xml_string(source_xml.decode())
    result=mujoco.MjModel.from_xml_path(str(output/'scene.xml'))
    a,b=mujoco.MjData(original),mujoco.MjData(result)
    mujoco.mj_forward(original,a);mujoco.mj_forward(result,b)
    for name in ('whole_visual','parking_support','nested_mesh','rail_carriage','inside_surface'):
        old,new=original.geom(name).id,result.geom(name).id
        np.testing.assert_allclose(b.geom_xpos[new],a.geom_xpos[old],atol=1e-12)
        np.testing.assert_allclose(b.geom_xmat[new],a.geom_xmat[old],atol=1e-12)
        for attribute in ('geom_type','geom_size','geom_contype','geom_conaffinity','geom_group',
                          'geom_friction','geom_solref','geom_solimp','geom_priority','geom_margin','geom_gap'):
            np.testing.assert_array_equal(getattr(result,attribute)[new],getattr(original,attribute)[old])
    np.testing.assert_allclose(b.site_xpos[result.site('parking_slot').id],a.site_xpos[original.site('parking_slot').id],atol=1e-12)
    assert (result.nq,result.nv,result.nu)==(1,1,1)
    for attribute in ('jnt_axis','jnt_range','actuator_gainprm','actuator_biasprm','actuator_ctrlrange'):
        np.testing.assert_array_equal(getattr(result,attribute),getattr(original,attribute))
    assert result.nexclude==original.nexclude==1


def test_native_flight_corridor_retains_crossing_geometry_and_heightfields(tiny_field_subset):
    from rm27_sim.integration.native_scene import _select_region
    root, config, _ = tiny_field_subset
    asset = root.find('asset')
    ET.SubElement(asset, 'hfield', name='route_terrain', nrow='2', ncol='2', size='.6 .5 .2 .1')
    ET.SubElement(asset, 'hfield', name='outside_terrain', nrow='2', ncol='2', size='.6 .5 .2 .1')
    world = root.find('worldbody')
    ET.SubElement(world, 'geom', name='crossing_terrain', type='hfield', hfield='route_terrain',
                  pos='.8 -.5 0', **{'class': 'collision'})
    ET.SubElement(world, 'geom', name='outside_terrain', type='hfield', hfield='outside_terrain',
                  pos='8 -.5 0', **{'class': 'collision'})
    source_xml = ET.tostring(root, encoding='unicode')
    selected, counts, bounds = _select_region(root, config['regions'][0], config['whole_bodies'])
    assert ET.tostring(root, encoding='unicode') == source_xml
    names = {g.get('name') for g in selected.find('worldbody').iter('geom')}
    assert {'inside_surface', 'crossing_surface', 'crossing_terrain', 'rail_carriage'} <= names
    assert not {'outside_surface', 'outside_terrain', 'subset_test_floor'} & names
    assert counts['hfields_retained'] == 1 and counts['crossing_retained'] >= 2
    assert bounds['crossing_surface'][1][1] > 1  # Crossing source mesh is retained whole.
    original = mujoco.MjModel.from_xml_string(source_xml)
    current = mujoco.MjModel.from_xml_string(ET.tostring(selected, encoding='unicode'))
    before, after = mujoco.MjData(original), mujoco.MjData(current)
    mujoco.mj_forward(original, before); mujoco.mj_forward(current, after)
    for name in ('crossing_surface', 'crossing_terrain', 'rail_carriage'):
        old, new = original.geom(name).id, current.geom(name).id
        np.testing.assert_array_equal(before.geom_xpos[old], after.geom_xpos[new])
        np.testing.assert_array_equal(before.geom_xmat[old], after.geom_xmat[new])
        for field in ('geom_type', 'geom_size', 'geom_contype', 'geom_conaffinity',
                      'geom_friction', 'geom_solref', 'geom_solimp'):
            np.testing.assert_array_equal(getattr(original, field)[old], getattr(current, field)[new])
    assert current.nq == 1 and current.actuator('native_drive').id == 0
    assert current.nhfield == 1 and current.hfield_size[0].tolist() == [.6, .5, .2, .1]


@pytest.mark.parametrize('narrow_seam', [False, True])
def test_native_ground_reference_includes_transparent_collision_and_reports_visible_surface(narrow_seam):
    from rm27_sim.integration.native_scene import ground_reference
    root = ET.fromstring('''<mujoco><worldbody>
      <geom name="native_collision" type="box" pos="9 0 -.051" size="1 1 .05" rgba="0 1 0 0"/>
      <geom name="native_basement" type="box" pos="9 0 -.35" size="1 1 .05" rgba="0 1 0 0"/>
      <geom name="native_visual" type="box" pos="9 0 -.052" size="1 1 .05" contype="0" conaffinity="0"/>
      <body name="aircraft" pos="9 0 1"><freejoint/><geom type="sphere" size=".01" mass=".142"/></body>
      </worldbody></mujoco>''')
    raised = []
    if narrow_seam:
        # A 100-micrometre center gap defeats both the center ray and the
        # regular grid. The unchanged finite aircraft footprint spans its lips.
        for sign in (-1, 1):
            name = f'seam_lip_{sign}'
            ET.SubElement(root.find('worldbody'), 'geom', name=name, type='box',
                          pos=f'9 {sign*.01005} -.0485', size='.1 .01 .05', rgba='0 1 0 0')
            raised.append(name)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    info = dict(landing_geom_names=['native_collision', 'native_basement', *raised], takeoff_xy_m=[9., 0.],
                landing_bounds_xy_m=[[8.75, -.25], [9.25, .25]],
                route_bounds_nwu_m=[[8., -1., -.5], [10., 1., 2.]], aircraft_body='aircraft')
    before = data.qpos.copy()
    result = ground_reference(model, data, info)
    expected_ground = .0015 if narrow_seam else -.001
    assert result['ground_z_m'] == pytest.approx(expected_ground)
    assert result['center_collision_ground_z_m'] == pytest.approx(-.001)
    assert result['range_surface_z_m'] == pytest.approx(-.002)
    assert result['surface_difference_m'] == pytest.approx(-.002 - expected_ground)
    assert result['ground_geom_name'] in (raised or ['native_collision'])
    assert result['range_geom_name'] == 'native_visual'
    assert len(result['sampled_support']) == 25
    assert {model.geom(g).name for g in result['landing_geom_ids']} == {'native_collision', *raised}
    np.testing.assert_array_equal(data.qpos, before)
    assert data.time == 0
    model.geom_rgba[model.geom('native_visual').id, 3] = 0
    with pytest.raises(ValueError, match='no visible surface'):
        ground_reference(model, data, info)


@pytest.mark.parametrize('key',['visual_geoms','whole_bodies','spatial_bodies'])
def test_field_subset_rejects_missing_source_names(tiny_field_subset,key):
    from rm27_sim.integration.field_subset import select_subset
    root,config,_=tiny_field_subset
    before=ET.tostring(root)
    config[key]=['missing_native_component']
    with pytest.raises(ValueError):
        select_subset(root,config)
    assert ET.tostring(root)==before


@pytest.mark.parametrize('bounds',[
    [[0,0,0]], [[0,0],[1,1]], [[1,0,0],[0,1,1]],
    [[0,0,0],[0,1,1]], [[0,0,0],[1,float('nan'),1]],
    [[0,0,0],[1,float('inf'),1]],
])
def test_field_subset_rejects_invalid_spatial_bounds(tiny_field_subset,bounds):
    from rm27_sim.integration.field_subset import select_subset
    root,config,_=tiny_field_subset
    config['regions']=[bounds]
    with pytest.raises(ValueError):
        select_subset(root,config)


def subset_config(tiny_field_subset, tmp_path):
    _, config, source = tiny_field_subset
    manifest = source/'assembly_manifest.json'
    manifest.write_text(json.dumps({'runtime_hashes': {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source.iterdir()
        if path.is_file() and path != manifest}}))
    field = tmp_path/'field-subset-source.json'
    field.write_text(json.dumps(dict(path=str(source/'model.xml'), source_commit='fixture',
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())))
    config['field_config'] = str(field)
    path = tmp_path/'subset-config.json'
    path.write_text(json.dumps(config))
    return path, source


def test_field_subset_copies_exact_dependencies_and_loads_without_source(tiny_field_subset,tmp_path):
    from rm27_sim.integration.field_subset import extract
    config, source = subset_config(tiny_field_subset, tmp_path)
    output = tmp_path/'self-contained'
    summary = extract(config, output)
    assert summary['passed'] and summary['original_inputs_unchanged']
    assert summary['rendering'] == summary['flight_control'] == 'NOT_RUN'
    assert len(summary['copied_assets']) == 1  # The same mesh is used in several places.
    for name, info in summary['copied_assets'].items():
        assert (output/name).read_bytes() == Path(info['source']).read_bytes()
    source.rename(tmp_path/'source-unavailable')
    model = mujoco.MjModel.from_xml_path(str(output/'scene.xml'))
    binary = mujoco.MjModel.from_binary_path(str(output/'scene.mjb'))
    assert model.ngeom == binary.ngeom == summary['geoms']
    assert model.nq == binary.nq == 1
    assert json.loads((output/'summary.json').read_text()) == summary


@pytest.mark.parametrize('failure', ['source_hash', 'existing_output', 'copy_failure'])
def test_field_subset_extraction_failure_preserves_original_inputs(tiny_field_subset,tmp_path,monkeypatch,failure):
    from rm27_sim.integration.field_subset import extract
    config, source = subset_config(tiny_field_subset, tmp_path)
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    output = tmp_path/'exclusive'
    if failure == 'source_hash':
        (source/'tetra.msh').write_bytes(b'changed input')
        before['tetra.msh'] = b'changed input'
        expected = ValueError
    elif failure == 'existing_output':
        output.mkdir()
        (output/'user.txt').write_text('keep')
        expected = FileExistsError
    else:
        def fail_copy(*args, **kwargs):
            raise OSError('injected storage failure')
        monkeypatch.setattr('rm27_sim.integration.field_subset.shutil.copyfile', fail_copy)
        expected = OSError
    with pytest.raises(expected):
        extract(config, output)
    assert {path.name: path.read_bytes() for path in source.iterdir()} == before
    if failure == 'source_hash':
        assert not output.exists()
    elif failure == 'existing_output':
        assert [path.name for path in output.iterdir()] == ['user.txt']
        assert (output/'user.txt').read_text() == 'keep'
    else:
        summary = json.loads((output/'summary.json').read_text())
        assert not summary['passed'] and summary['status'] == 'FAIL'
        assert 'injected storage failure' in summary['failure']


@pytest.mark.parametrize('existing_output', [False, True])
def test_field_subset_cli_reports_configuration_and_output_errors(tmp_path, existing_output):
    import subprocess
    import sys
    output = tmp_path/'output'
    if existing_output:
        output.mkdir()
        (output/'keep.txt').write_text('keep')
    result = subprocess.run([sys.executable, '-m', 'rm27_sim', 'extract-base-dock',
                             '--config', str(tmp_path/'missing.json'), '--output', str(output)],
                            cwd=ROOT, capture_output=True, text=True, timeout=20)
    assert result.returncode == 1
    assert '2027 scene extraction failed:' in result.stderr
    assert 'Traceback' not in result.stderr
    if existing_output:
        assert (output/'keep.txt').read_text() == 'keep'
    else:
        assert not output.exists()


@pytest.fixture
def tiny_subset_aircraft(tiny_development):
    from rm27_sim.paths import resolve_asset
    _,_,source,_=tiny_development
    config=ROOT/'configs/drone_v2.json'
    aircraft=json.loads(config.read_text())
    package=resolve_asset(aircraft['runtime_package'])
    if not (package/'model_info.json').is_file():
        pytest.skip('Configure the reviewed Ver2 runtime package for static geometry tests')
    root=expanded_root(source)
    dock=root.find("worldbody/body[@name='test_dock']")
    dock.set('pos','-.4 .7 .2')
    dock.set('quat','.9238795325112867 0 0 .3826834323650898')
    settings=dict(config=str(config),dock_body='test_dock',team='red',start_height_above_slot_m=2.)
    return root,settings,aircraft


def test_field_subset_aircraft_static_keyframes_native_poses_and_dimensions(tiny_subset_aircraft):
    from rm27_sim.integration.field_subset import add_aircraft
    root,settings,config=tiny_subset_aircraft
    dock=root.find("worldbody/body[@name='test_dock']")
    original_slots={item.get('name'):ET.tostring(item) for item in dock.findall('site')}
    result=add_aircraft(root,settings)
    assert result['team']=='red' and 'native dock team unverified' in result['team_assignment']
    assert result['default_state']=='mission_start' and result['active_aircraft']=='drone_1'
    assert len(result['vehicles'])==4 and all(not item['flight_verified'] for item in result['vehicles'])
    assert all(ET.tostring(dock.find(f"site[@name='{name}']"))==value for name,value in original_slots.items())
    for name,digest in result['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    data=mujoco.MjData(model)
    assert (model.nq,model.nv,model.nu,model.na,model.nkey)==(29,25,17,16,2)
    assert model.jnt_qposadr[model.joint('blue_base_slide').id]==0
    assert model.actuator('blue_base_drive').id==0
    np.testing.assert_array_equal(model.key_qpos[model.key('mission_start').id],model.qpos0)
    for state in ('parked','mission_start'):
        mujoco.mj_resetDataKeyframe(model,data,model.key(state).id)
        mujoco.mj_forward(model,data)
        np.testing.assert_array_equal(data.qvel,0)
        np.testing.assert_array_equal(data.ctrl,0)
        np.testing.assert_array_equal(data.act,0)
        dock_id=model.body('test_dock').id
        rotation=data.xmat[dock_id].reshape(3,3)
        for index in range(1,5):
            native=model.site(f'test_dock_slot_{index}').id
            alias=model.site(f'slot_{index}').id
            np.testing.assert_array_equal(data.site_xpos[alias],data.site_xpos[native])
            np.testing.assert_array_equal(data.site_xmat[alias],data.site_xmat[native])
            np.testing.assert_allclose(result['slots_world_m'][f'slot_{index}'],data.site_xpos[native],atol=1e-12)
            height=(settings['start_height_above_slot_m'] if state=='mission_start' and index==1
                    else config['com_height_above_bottom_m_assumed']+.001)
            body=model.body(f'drone_{index}').id
            np.testing.assert_allclose(data.xpos[body],data.site_xpos[native]+rotation@np.array([0,0,height]),atol=1e-12)
            np.testing.assert_allclose(data.xmat[body],data.xmat[dock_id],atol=1e-12)
            for rotor in range(4):
                site=model.site(f'drone_{index}_rotor_{rotor}').id
                actuator=model.actuator(f'drone_{index}_motor_{rotor}').id
                assert model.site_bodyid[site]==body
                assert model.actuator_trnid[actuator,0]==site
            if state=='parked':
                points=[]
                for geom in np.flatnonzero((model.geom_bodyid==body)&(model.geom_group==2)):
                    mesh=model.geom_dataid[geom]
                    start=model.mesh_vertadr[mesh]
                    vertices=model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
                    world=vertices@data.geom_xmat[geom].reshape(3,3).T+data.geom_xpos[geom]
                    points.append((world-data.xpos[body])@rotation)
                points=np.concatenate(points)
                np.testing.assert_allclose(points.max(0)-points.min(0),
                    [config['outer_width_m'],config['outer_width_m'],config['outer_height_m']],atol=2e-6)
                assert points[:,2].min()==pytest.approx(-config['com_height_above_bottom_m_assumed'],abs=2e-6)
    np.testing.assert_allclose(result['mission_start_world_m'],data.xpos[model.body('drone_1').id],atol=1e-12)


@pytest.mark.parametrize('height',[.3,5.])
def test_field_subset_aircraft_accepts_declared_height_bounds(tiny_subset_aircraft,height):
    from rm27_sim.integration.field_subset import add_aircraft
    root,settings,_=tiny_subset_aircraft
    settings['start_height_above_slot_m']=height
    result=add_aircraft(root,settings)
    assert result['start_height_above_slot_m']==height
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    np.testing.assert_allclose(data.xpos[model.body('drone_1').id]-data.site_xpos[model.site('slot_1').id],
                               [0,0,height],atol=1e-12)


@pytest.mark.parametrize('key,value',[
    ('start_height_above_slot_m',.299),('start_height_above_slot_m',5.001),
    ('start_height_above_slot_m',float('nan')),('start_height_above_slot_m',True),
    ('start_height_above_slot_m','2'),('team','purple'),('dock_body','missing_dock'),
    ('config','configs/drone.json'),
])
def test_field_subset_aircraft_rejects_invalid_initialization(tiny_subset_aircraft,key,value):
    from rm27_sim.integration.field_subset import add_aircraft
    root,settings,_=tiny_subset_aircraft
    before=ET.tostring(root)
    settings[key]=value
    with pytest.raises(ValueError):
        add_aircraft(root,settings)
    assert ET.tostring(root)==before


@pytest.fixture
def visual_setup_source(tmp_path):
    """Small real contact model exercising the source-verification lifecycle."""
    source = tmp_path / 'visual-source'
    source.mkdir()
    xml = '''<mujoco><option timestep=".002"/>
      <worldbody><geom name="native_floor" type="plane" size="0 0 .1"/>
      <body name="drone_1" pos="0 0 2" quat=".923879532511 0 0 .382683432365">
        <freejoint name="drone_1_free"/>
        <geom name="vehicle_bottom" type="sphere" size=".0225" mass=".15"/>
        <site name="drone_1_bottom" pos="0 0 -.0225" size=".001"/>
      </body></worldbody></mujoco>'''
    scene = source / 'scene.xml'
    scene.write_text(xml)
    field = tmp_path / 'native-field'
    field.mkdir()
    (field / 'model.xml').write_text(xml)
    runtime = {'model.xml': hashlib.sha256(xml.encode()).hexdigest()}
    manifest = field / 'assembly_manifest.json'
    manifest.write_text(json.dumps({'runtime_hashes': runtime}))
    configuration = tmp_path / 'visual-field.json'
    configuration.write_text(json.dumps(dict(path=str(field / 'model.xml'),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())))
    (source / 'summary.json').write_text(json.dumps(dict(passed=True, status='PASS',
        scene_sha256=runtime['model.xml'], config={'field_config': str(configuration)},
        source_runtime_sha256=runtime, copied_assets={}, aircraft={'source_sha256': {}})))
    return source, runtime['model.xml'], field


def test_hangar_top_setup_uses_native_rim_height_and_preserves_original_geometry(visual_setup_source, tmp_path):
    from rm27_sim.integration.visual_scene import prepare_scene, SUPPORT_NAME
    source, _, _ = visual_setup_source
    root = ET.parse(source/'scene.xml').getroot()
    world = root.find('worldbody')
    dock = ET.SubElement(world, 'body', name='dock', quat='.9238795325112867 0 0 .3826834323650898')
    boxes = [('bottom', [0,0,.08], [.15,.15,.08]),
             ('west', [-.1475,0,.18], [.0025,.15,.02]),
             ('east', [.1475,0,.18], [.0025,.15,.02]),
             ('south', [0,-.1475,.18], [.145,.0025,.02]),
             ('north', [0,.1475,.18], [.145,.0025,.02]),
             ('divider_x', [0,0,.18], [.0025,.145,.02]),
             ('divider_y', [0,0,.18], [.145,.0025,.02])]
    for name, position, size in boxes:
        ET.SubElement(dock, 'geom', name='dock_'+name, type='box',
                      pos=' '.join(map(str, position)), size=' '.join(map(str, size)))
    for index, (x,y) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)], 1):
        ET.SubElement(dock, 'site', name=f'dock_slot_{index}', pos=f'{x*.07375} {y*.07375} .16')
    ET.ElementTree(root).write(source/'scene.xml', encoding='unicode')
    digest = hashlib.sha256((source/'scene.xml').read_bytes()).hexdigest()
    summary = json.loads((source/'summary.json').read_text())
    summary['scene_sha256'] = digest
    summary['aircraft']['dock_body'] = 'dock'
    (source/'summary.json').write_text(json.dumps(summary))
    original = (source/'scene.xml').read_bytes()
    result = prepare_scene(source, tmp_path/'hangar-top', expected_scene_sha256=digest, camera_config={},
                           start_mode='hangar_top', lift_height_m=2.5365, initial_yaw_degrees=15.,
                           fixture_position_world_m=(3,0,2.608))
    model = mujoco.MjModel.from_binary_path(result['compiled_model'])
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert result['start_mode'] == 'hangar_top'
    assert result['support']['top_world_z_m'] == pytest.approx(.2)
    assert result['support']['remove_after_liftoff'] is False
    np.testing.assert_allclose(model.geom(SUPPORT_NAME).size, [.07125,.07125,.02])
    np.testing.assert_allclose(data.geom_xmat[model.geom(SUPPORT_NAME).id], data.xmat[model.body('dock').id])
    assert result['initial_world_m'][2] == pytest.approx(.2235)
    assert data.ncon == 0
    mujoco.mj_step(model, data, nstep=250)
    mujoco.mj_forward(model, data)
    assert data.ncon > 0 and np.linalg.norm(data.qvel) < 1e-5
    assert data.qpos[2] == pytest.approx(.2225, abs=2e-4)
    assert all(model.geom(SUPPORT_NAME).id in contact.geom for contact in data.contact)
    assert (source/'scene.xml').read_bytes() == original
    output_root = ET.parse(result['scene']).getroot()
    assert ET.tostring(output_root.find("worldbody/body[@name='dock']")) == ET.tostring(dock)


def test_visual_setup_real_contacts_camera_and_state_preserving_support_removal(visual_setup_source,tmp_path):
    from rm27_sim.integration.visual_scene import prepare_scene, remove_support, SUPPORT_NAME, BEACON_NAME
    source, digest, field = visual_setup_source
    before = {str(path): path.read_bytes() for path in (*source.iterdir(), *field.iterdir())}
    output = tmp_path / 'visual-private'
    result = prepare_scene(source, output, expected_scene_sha256=digest, camera_config={},
                           fixture_position_world_m=(3, 0, 2.608))
    assert result['passed'] and result['original_inputs_unchanged']
    assert result['flight_control'] == result['rendering'] == 'NOT_RUN'
    assert result['landmark']['source_kind'] == 'simulation_fixture'
    assert result['landmark']['native_field_qualification'] is False
    assert result['approach_corridor']['clear']
    assert {str(path): path.read_bytes() for path in (*source.iterdir(), *field.iterdir())} == before
    model = mujoco.MjModel.from_binary_path(result['compiled_model'])
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.xquat[model.body('drone_1').id], [1,0,0,0])
    np.testing.assert_allclose(model.cam_pos[model.camera('sitl_camera').id], [.06,0,.008])
    assert model.geom(BEACON_NAME).id >= 0
    with pytest.raises(ValueError,match='5 cm'):
        remove_support(model,data)
    mujoco.mj_step(model,data,nstep=500)
    mujoco.mj_forward(model,data)
    assert data.ncon > 0
    assert abs(data.qvel[2]) < 1e-6
    # MuJoCo's declared soft-contact model permits sub-millimetre penetration.
    assert data.qpos[2] == pytest.approx(2 - .001,abs=1e-3)
    forces = []
    for index, contact in enumerate(data.contact):
        if model.geom(SUPPORT_NAME).id in contact.geom:
            force = np.zeros(6)
            mujoco.mj_contactForce(model,data,index,force)
            forces.append(force[0])
    assert sum(forces) == pytest.approx(.15 * 9.81,rel=1e-5)
    # A synthetic lifted state isolates the removal operation; it is not scored
    # as a flight. Actual live-PX4 lift belongs to the experiment integration.
    data.qpos[2] += .6
    mujoco.mj_forward(model,data)
    state = {key: getattr(data,key).copy() for key in ('qpos','qvel','act','ctrl','qacc','sensordata')}
    timestamp = data.time
    event = remove_support(model,data)
    assert event['state_mutation'] is False and data.time == timestamp
    for key,value in state.items():
        np.testing.assert_array_equal(getattr(data,key),value)
    identifier = model.geom(SUPPORT_NAME).id
    assert model.geom_contype[identifier] == model.geom_conaffinity[identifier] == 0
    assert model.geom_group[identifier] == 5 and model.geom_rgba[identifier,3] == 0


@pytest.mark.parametrize('failure',['scene_hash','field_hash','existing_output','clearance'])
def test_visual_setup_refuses_changed_sources_and_invalid_setup(visual_setup_source,tmp_path,failure):
    from rm27_sim.integration.visual_scene import prepare_scene
    source,digest,field = visual_setup_source
    output = tmp_path / 'refused-visual'
    expected = ValueError
    if failure == 'scene_hash':
        (source / 'scene.xml').write_text('<mujoco/>')
    elif failure == 'field_hash':
        (field / 'model.xml').write_text('<mujoco/>')
    elif failure == 'existing_output':
        output.mkdir()
        (output / 'keep').write_text('user content')
        expected = FileExistsError
    else:
        root = ET.parse(source / 'scene.xml').getroot()
        ET.SubElement(root.find('worldbody'),'geom',name='native_obstruction',type='box',
                      pos='0 0 1.94',size='.2 .2 .03')
        ET.ElementTree(root).write(source / 'scene.xml',encoding='unicode')
        digest = hashlib.sha256((source / 'scene.xml').read_bytes()).hexdigest()
        summary = json.loads((source / 'summary.json').read_text())
        summary['scene_sha256'] = digest
        (source / 'summary.json').write_text(json.dumps(summary))
    with pytest.raises(expected):
        prepare_scene(source,output,expected_scene_sha256=digest,camera_config={})
    if failure == 'existing_output':
        assert (output / 'keep').read_text() == 'user content'
    elif failure == 'clearance':
        assert json.loads((output / 'summary.json').read_text())['status'] == 'FAIL'
    else:
        assert not output.exists()
