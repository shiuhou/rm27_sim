"""Image geometry, source admission and bounded setpoints before live SITL."""
import io
import json
import math
import hashlib
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from rm27_sim.autopilot.bridge.frames import attitude_to_ap
from rm27_sim.autopilot.visual_heading import (
    VisualHeading, admit_measurement, load_config, measured_pixel, pixel_heading, rate_limited_yaw, rotation,
)
from rm27_sim.paths import ROOT
from rm27_sim.replay.onboard_camera import CameraConfig


def settings():
    result = json.loads((ROOT / 'configs/visual_heading.json').read_text())
    result['hover_height_m'] = 2.6
    return result


def navigation(timestamp, quaternion=None):
    return dict(heartbeat_time=timestamp, local_time=timestamp,
        attitude_time=timestamp, estimator_time=timestamp,
        local_position=[0., 0., -2.6], local_velocity=[0., 0., 0.],
        quaternion=quaternion if quaternion is not None else [1., 0., 0., 0.],
        estimator_flags=47,
        source_timing={kind: {'valid': True} for kind in
                       ('LOCAL_POSITION_NED', 'ATTITUDE_QUATERNION', 'ESTIMATOR_STATUS')})


def observation(sequence=1, timestamp_ns=10_000_000_000, *, epoch=0, pixel=(319.5,239.5)):
    stamp = timestamp_ns // 1000
    return dict(metadata=dict(stream_id=epoch,source_sequence=sequence,timestamp_ns=timestamp_ns,
            clock_domain='mujoco_simulation', timestamp_semantic='simulation_state',
            source_kind='simulation', format=dict(width=640, height=480, fourcc='RGB3')),
        estimate=dict(rgb_stream=dict(stream_epoch=epoch,source_sequence=sequence,simulation_timestamp_us=stamp),
            pixel_measurement=dict(valid=True,new_measurement=True,tracker_confirmed=True,
                source_metadata_valid=True,selected_count=1,source_sequence=sequence,timestamp_us=stamp,
                source_width=640,source_height=480,timestamp_source='simulation_time_us',
                center=dict(valid=True,x=pixel[0],y=pixel[1]))),
        telemetry=navigation(timestamp_ns/1e9),
        host_processing_started_monotonic_ns=90_000_000_000,
        host_processing_completed_monotonic_ns=90_001_000_000)


@pytest.mark.parametrize('world_yaw_degrees',[-30.,0.,30.])
def test_pixel_heading_uses_frd_attitude_and_image_right_sign(world_yaw_degrees):
    camera = CameraConfig()
    angle = math.radians(world_yaw_degrees)
    # MuJoCo FLU->NWU positive yaw becomes negative yaw in PX4 FRD->NED.
    quaternion = attitude_to_ap([math.cos(angle/2),0,0,math.sin(angle/2)])
    focal = camera.height / (2*math.tan(math.radians(camera.vertical_fov_degrees)/2))
    for relative_degrees in (-15.,0.,15.):
        x = 319.5 + focal*math.tan(math.radians(relative_degrees))
        actual = pixel_heading([x,239.5],camera,quaternion)
        assert actual == pytest.approx(math.radians(relative_degrees-world_yaw_degrees),abs=1e-12)
    # Image height alone does not change horizontal bearing for a level mount.
    assert pixel_heading([319.5,400.],camera,quaternion) == pytest.approx(-angle,abs=1e-12)


def test_pixel_heading_uses_declared_mount_and_rejects_vertical_or_invalid_rays():
    # Camera looks body-left: optical right=body-forward, optical up=body-up.
    left = CameraConfig(xyaxes=(1.,0.,0.,0.,0.,1.))
    assert pixel_heading([319.5,239.5],left,[1.,0.,0.,0.]) == pytest.approx(-math.pi/2)
    downward = CameraConfig(xyaxes=(0.,-1.,0.,1.,0.,0.))
    with pytest.raises(ValueError,match='no horizontal bearing'):
        pixel_heading([319.5,239.5],downward,[1.,0.,0.,0.])
    for pixel in ([-1,1],[640,0],[0,480],[float('nan'),0],[1]):
        with pytest.raises(ValueError):
            pixel_heading(pixel,CameraConfig(),[1.,0.,0.,0.])
    for quaternion in ([0,0,0,0],[1,0,0],[float('inf'),0,0,0]):
        with pytest.raises(ValueError):
            rotation(quaternion)


@pytest.mark.parametrize('yaw,goal,rate,elapsed,expected', [
    (0., 30., 20., .25, 5.),
    (0., -30., 20., .25, -5.),
    (179., -179., 10., .1, 180.),
    (-179., 179., 10., .1, -180.),
    (3., 4., 20., .25, 4.),
    (3., -30., 20., 0., 3.),
    (3., -30., 0., .25, 3.),
])
def test_rate_limited_yaw_uses_shortest_angle_without_overshooting(yaw,goal,rate,elapsed,expected):
    actual = rate_limited_yaw(math.radians(yaw),math.radians(goal),math.radians(rate),elapsed)
    assert actual == pytest.approx(math.radians(expected),abs=1e-12)


@pytest.mark.parametrize('yaw,goal,rate,elapsed', [
    (float('nan'), 0., 1., .1),
    (0., float('inf'), 1., .1),
    (0., 1., float('inf'), .1),
    (0., 1., 1., float('nan')),
    (0., 1., -1., .1),
    (0., 1., 1., -.1),
])
def test_rate_limited_yaw_rejects_invalid_step_inputs(yaw,goal,rate,elapsed):
    with pytest.raises(ValueError,match='finite angles and nonnegative'):
        rate_limited_yaw(yaw,goal,rate,elapsed)


def test_measurement_timestamp_uses_protocol_floor_and_separate_host_epoch():
    result = observation(timestamp_ns=10_000_000_789)
    assert measured_pixel(result,10.1,.3,CameraConfig()) == [319.5,239.5]
    # Changing an unrelated host clock epoch cannot change source age validity.
    result['host_processing_started_monotonic_ns'] += 10**18
    result['host_processing_completed_monotonic_ns'] += 10**18
    assert measured_pixel(result,10.1,.3,CameraConfig()) == [319.5,239.5]
    assert measured_pixel(result,10.301,.3,CameraConfig()) is None
    assert measured_pixel(result,9.999,.3,CameraConfig()) is None


@pytest.mark.parametrize('section,key,value',[
    ('pixel_measurement','valid',False),('pixel_measurement','new_measurement',False),
    ('pixel_measurement','tracker_confirmed',False),('pixel_measurement','source_metadata_valid',False),
    ('pixel_measurement','selected_count',2),('pixel_measurement','source_sequence',2),
    ('pixel_measurement','timestamp_us',9_000_000),('pixel_measurement','source_width',320),
    ('pixel_measurement','source_height',240),('pixel_measurement','timestamp_source','host_monotonic_us'),
    ('rgb_stream','stream_epoch',1),('rgb_stream','source_sequence',2),
    ('rgb_stream','simulation_timestamp_us',9_000_000),
])
def test_measurement_rejects_prediction_ambiguity_and_mismatched_lineage(section,key,value):
    result = observation()
    result['estimate'][section][key] = value
    assert measured_pixel(result,10.1,.3,CameraConfig()) is None


class Results:
    def __init__(self):
        self.next = None
    def poll(self):
        result,self.next = self.next,None
        return result


def policy(mode='heading'):
    config = settings()
    config['visual']['mode'] = mode
    source = dict(landmark=dict(center_world_m=[3,0,2.608],front_normal_world=[-1,0,0]),
                  approach_corridor=dict(clear=True))
    observer = Results()
    result = VisualHeading(config,source,observer,io.StringIO())
    result.summary['setup_clear'] = True
    result.start(10.,dict(quaternion=[1.,0.,0.,0.]))
    return result,observer


def test_setpoint_admits_each_new_frame_once_and_bounds_yaw_rate():
    result,observer = policy()
    observer.next = observation(pixel=(400.,239.5))
    position,yaw = result.setpoint(10.04, navigation(10.04))
    np.testing.assert_array_equal(position,[0,0,-2.6])
    assert yaw == pytest.approx(math.radians(30)*.04)
    assert result.summary['accepted_measurements'] == 1
    observer.next = observation(pixel=(200.,239.5))  # Same identity cannot reverse the goal.
    _,second = result.setpoint(10.08, navigation(10.08))
    assert second > yaw and result.summary['accepted_measurements'] == 1
    assert result.summary['rejected_measurements'] == 1
    observer.next = observation(sequence=0,timestamp_ns=10_050_000_000,pixel=(200.,239.5))
    result.setpoint(10.12, navigation(10.12))
    assert result.summary['accepted_measurements'] == 1
    observer.next = observation(sequence=0,timestamp_ns=10_150_000_000,epoch=1,pixel=(200.,239.5))
    _,restarted = result.setpoint(10.16, navigation(10.16))
    assert result.summary['accepted_measurements'] == 2
    assert restarted < second + math.radians(30)*.04
    # When the latest admitted measurement expires, do not continue slewing.
    _,before = result.setpoint(10.5, navigation(10.5))
    _,after = result.setpoint(10.6, navigation(10.6))
    assert before == after


def test_passive_policy_keeps_heading_and_visual_start_requires_support_release():
    result,observer = policy('passive')
    observer.next = observation(pixel=(400.,239.5))
    position,yaw = result.setpoint(10.04, navigation(10.04))
    assert yaw == 0
    np.testing.assert_array_equal(position,[0,0,-2.6])
    assert result.summary['accepted_measurements'] == 1
    result.summary['setup_clear'] = False
    with pytest.raises(RuntimeError,match='setup support'):
        result.start(10.1,dict(quaternion=[1.,0.,0.,0.]))


def test_standoff_stops_position_updates_when_observation_expires():
    result,observer = policy('standoff')
    result.goal_position = np.array([2.,0.,-2.6])
    observer.next = observation()
    position,_ = result.setpoint(10.04, navigation(10.04))
    assert position[0] == pytest.approx(.2*.04)
    stale_position,_ = result.setpoint(10.5, navigation(10.5))
    np.testing.assert_array_equal(stale_position,position)


def test_standoff_alignment_requires_measured_heading_not_only_the_command():
    result,observer = policy('standoff')
    result.goal_position = np.array([2.,0.,-2.6])
    angle = math.radians(15)
    quaternion = [math.cos(angle/2),0.,0.,math.sin(angle/2)]
    result.start(10.,dict(quaternion=quaternion))
    focal = 480/(2*math.tan(math.radians(70)/2))
    for index in range(1,26):
        stamp = 10 + index*.04
        # Light is north; a measured 15-degree right-yaw means it lies left in
        # the image. The firmware attitude deliberately has not followed the
        # requested yaw yet. A command reaching zero is not physical alignment.
        observer.next = observation(sequence=index,timestamp_ns=round(stamp*1e9),
                                    pixel=(319.5-focal*math.tan(angle),239.5))
        observer.next['telemetry']['quaternion'] = quaternion
        position,_ = result.setpoint(stamp,navigation(stamp, quaternion))
        np.testing.assert_array_equal(position,[0,0,-2.6])


def test_stress_motion_continues_with_stale_camera_but_visual_yaw_holds():
    result, observer = policy()
    config = load_config(ROOT/'configs/visual_tracking_stress.json')
    result.stress = config['visual']['stress']
    result.summary['tracking_stress'] = dict(stale_setpoints=0, stale_yaw_changes=0,
        blackout_frames=0, blackout_accepted_measurements=0)
    observer.next = observation(pixel=(400.,239.5))
    _, before = result.setpoint(10.04, navigation(10.04))
    # At4.5s into the actual excitation the pilot reference is lateral;
    # the only image is stale, so it cannot keep changing visual yaw.
    position, after = result.setpoint(18.5, navigation(18.5))
    assert abs(position[1]) > .1 and after == before
    assert result.summary['tracking_stress']['stale_setpoints'] == 1
    assert result.summary['tracking_stress']['stale_yaw_changes'] == 0
    for stamp in (10., 14., 26., 27.):
        np.testing.assert_array_equal(result.stress_position(stamp-10), [0,0,-2.6])
    # The experiment exposes full-black pixels with explicit provenance,
    # rather than fabricating an invalid detector response downstream.
    pixels = np.full((480,640,3), 23, np.uint8)
    metadata = dict(timestamp_ns=19_100_000_000)
    result.camera_effect(pixels, metadata)
    assert not pixels.any() and metadata['synthetic_camera_effect']['kind'] == 'full_lens_blackout'
    assert result.summary['tracking_stress']['blackout_frames'] == 1


@pytest.mark.parametrize('change', [
    {'mode':'standoff'}, {'stress':None},
    {'stress':{'lateral_amplitude_m':.21}}, {'stress':{'period_s':float('nan')}},
    {'stress':{'blackout_s':[9,9.1]}}, {'stress':{'blackout_s':[2,3]}},
    {'stress':{'blackout_s':[9,True]}}, {'stress':{'duration_s':25}},
])
def test_stress_rejects_unsafe_or_unexercisable_profiles(tmp_path, change):
    config = load_config(ROOT/'configs/visual_tracking_stress.json')
    if isinstance(change.get('stress'),dict):
        config['visual']['stress'].update(change['stress'])
    else:
        config['visual'].update(change)
    path = tmp_path/'stress.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize('section,key,value',[
    ('visual','mode','unsupported'),('visual','initial_yaw_degrees',True),
    ('visual','max_observation_age_s',float('nan')),('visual','stand_off_m',.5),
    ('visual','max_yaw_rate_deg_s',46),('camera','fps',20),('camera','width',320),
    ('camera','max_payload_bytes',1),
])
def test_visual_config_rejects_invalid_profile_and_bounds(tmp_path,section,key,value):
    config = settings()
    config.pop('hover_height_m')
    config[section][key] = value
    path = tmp_path / 'invalid.json'
    path.write_text(json.dumps(config))
    with pytest.raises((ValueError,TypeError)):
        load_config(path)


@pytest.mark.parametrize('scene', [None,{},dict(subset='missing')])
def test_visual_config_rejects_incomplete_scene_before_runtime(tmp_path,scene):
    config = settings()
    config.pop('hover_height_m')
    config['scene'] = scene
    path = tmp_path / 'invalid-scene.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_config(path)


def test_native_config_keeps_range_measurement_separate_from_height_fusion(tmp_path):
    path = ROOT / 'configs/visual_standoff_native.json'
    config = load_config(path)
    assert config['scene']['start_mode'] == 'hangar_top'
    assert config['visual']['initial_yaw_degrees'] == 15
    assert config['px4_parameters']['EKF2_RNG_CTRL'] == 0
    assert config['camera']['max_frames'] == 1100
    for value in (1, True, -1):
        config['px4_parameters']['EKF2_RNG_CTRL'] = value
        invalid = tmp_path / 'bad-height-fusion.json'
        invalid.write_text(json.dumps(config))
        with pytest.raises(ValueError):
            load_config(invalid)
    config['px4_parameters']['EKF2_RNG_CTRL'] = 0
    config['visual']['landmark_source'] = 'simulation_fixture'
    invalid.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_config(invalid)


def test_hangar_top_clearance_preserves_scene_and_rejects_contact():
    result, _ = policy('passive')
    result.scene = {'start_mode':'hangar_top'}
    result.summary.update(setup_clear=False, support_removed=False)
    plant = SimpleNamespace(contacts=lambda: [{'geoms':['floor','drone']}])
    with pytest.raises(ValueError, match='contact-free'):
        result.release_support(plant)
    assert not result.summary['setup_clear']
    plant.contacts = lambda: []
    result.release_support(plant)
    assert result.summary['setup_clear'] and not result.summary['support_removed']
    assert result.summary['support_removal']['native_geometry_mutated'] is False


@pytest.fixture
def native_admission(tmp_path,monkeypatch):
    """Verified tiny field with the real native lens/rail naming contract."""
    from rm27_sim.integration import visual_landmark
    from rm27_sim.integration.visual_scene import BEACON_NAME, SUPPORT_NAME
    xml = f'''<mujoco><option timestep=".002"/>
      <asset><mesh name="visual_116" vertex="0 0 0 .02 0 0 0 .02 0 0 0 .02"
        face="0 2 1 0 1 3 0 3 2 1 2 3"/></asset>
      <worldbody><geom name="native_floor" type="plane" size="0 0 .1"/>
       <geom name="{SUPPORT_NAME}" type="box" pos="0 0 1.95" size=".2 .2 .02"/>
       <geom name="{BEACON_NAME}" type="sphere" pos="1 0 2.12" size=".07" rgba="0 1 0 1"/>
       <body name="blue_rail_carriage" pos="3 0 1.9"><joint name="blue_base_slide" type="slide"/>
        <geom name="visual_116" type="mesh" mesh="visual_116" mass="1" rgba="0 .4 0 1"/>
       </body>
       {''.join(f'<body name="drone_{i}" pos="{0 if i==1 else i+4} 0 2"><freejoint/><geom type="sphere" size=".02" mass=".15"/></body>' for i in range(1,5))}
      </worldbody></mujoco>'''
    field = tmp_path / 'model.xml'
    field.write_text(xml)
    runtime = {'model.xml':hashlib.sha256(field.read_bytes()).hexdigest()}
    manifest = tmp_path / 'assembly_manifest.json'
    manifest.write_text(json.dumps(dict(runtime_hashes=runtime)))
    field_config = tmp_path / 'current-field.json'
    field_config.write_text(json.dumps(dict(path=str(field),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())))
    mapping = tmp_path / 'native-map.json'
    mapping.write_text(json.dumps(dict(field_config=str(field_config),
        field_sha256=runtime['model.xml'],marker_center_m=[3.,0.,2.],
        marker_normal=[-.968,0.,.25],marker_radius_m=.0285,marker_illumination_state_modelled=False)))
    monkeypatch.setattr(visual_landmark,'MAP_CONFIG',mapping)
    scene = dict(hold_world_m=[0.,0.,2.],source_runtime_sha256=runtime,
        native_landmark=dict(source_configuration=str(mapping),
          configuration_sha256=hashlib.sha256(mapping.read_bytes()).hexdigest(),
          center_world_m=[3.,0.,2.],front_normal_world=[-.968,0.,.25],radius_m=.0285))
    model = mujoco.MjModel.from_xml_path(str(field))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    return SimpleNamespace(model=model,data=data),scene,field


def _integration_state(model,data):
    signature = mujoco.mjtState.mjSTATE_INTEGRATION
    result = np.empty(mujoco.mj_stateSize(model,signature))
    mujoco.mj_getState(model,data,result,signature)
    return result


def test_native_admission_hides_only_fixture_and_preserves_physical_state(native_admission):
    from rm27_sim.integration.visual_landmark import admit_native_landmark
    from rm27_sim.integration.visual_scene import BEACON_NAME
    plant,scene,_ = native_admission
    model,data = plant.model,plant.data
    state = _integration_state(model,data)
    fixture = model.geom(BEACON_NAME).id
    masks = {key:getattr(model,key).copy() for key in ('geom_contype','geom_conaffinity','geom_group')}
    visual = mujoco.MjvScene(model,maxgeom=100)
    options = mujoco.MjvOption()
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model,camera)
    mujoco.mjv_updateScene(model,data,options,None,camera,mujoco.mjtCatBit.mjCAT_ALL,visual)
    assert any(g.objtype==mujoco.mjtObj.mjOBJ_GEOM and g.objid==fixture for g in visual.geoms[:visual.ngeom])
    result = admit_native_landmark(plant,scene,1.)
    np.testing.assert_array_equal(_integration_state(model,data),state)
    assert result['landmark']['source_kind'] == 'native_field'
    assert result['landmark']['geometry']['geom'] == 'visual_116'
    np.testing.assert_allclose(result['landmark']['front_normal_world'],np.array([-.968,0,.25])/np.linalg.norm([-.968,0,.25]))
    np.testing.assert_allclose(np.asarray(result['goal_world_m'])-result['landmark']['center_world_m'],
                               result['landmark']['front_normal_world'])
    assert result['approach_corridor']['clear']
    assert result['setup_mutation']['state_mutation'] is False
    assert model.geom_group[fixture] == 4
    assert model.geom_contype[fixture] == model.geom_conaffinity[fixture] == 0
    for key,values in masks.items():
        np.testing.assert_array_equal(np.delete(getattr(model,key),fixture),np.delete(values,fixture))
    mujoco.mjv_updateScene(model,data,options,None,camera,mujoco.mjtCatBit.mjCAT_ALL,visual)
    assert not any(g.objtype==mujoco.mjtObj.mjOBJ_GEOM and g.objid==fixture for g in visual.geoms[:visual.ngeom])
    assert any(g.objtype==mujoco.mjtObj.mjOBJ_GEOM and g.objid==model.geom('visual_116').id for g in visual.geoms[:visual.ngeom])


@pytest.mark.parametrize('failure',['map_hash','center','normal','radius','field_hash','late','moved_rail'])
def test_native_admission_refuses_bad_provenance_without_mutation(native_admission,failure):
    from rm27_sim.integration.visual_landmark import admit_native_landmark
    plant,scene,field = native_admission
    if failure == 'map_hash':scene['native_landmark']['configuration_sha256'] = '0'*64
    elif failure == 'center':scene['native_landmark']['center_world_m'][0] += .1
    elif failure == 'normal':scene['native_landmark']['front_normal_world'] = [-1,0,0]
    elif failure == 'radius':scene['native_landmark']['radius_m'] = .05
    elif failure == 'field_hash':field.write_text('<mujoco/>')
    elif failure == 'late':plant.data.time = .002
    else:plant.data.qpos[plant.model.jnt_qposadr[plant.model.joint('blue_base_slide').id]] = .1
    before = {key:getattr(plant.model,key).copy() for key in ('geom_contype','geom_conaffinity','geom_group')}
    with pytest.raises(ValueError):
        admit_native_landmark(plant,scene,1.)
    for key,values in before.items():
        np.testing.assert_array_equal(getattr(plant.model,key),values)


def test_native_admission_rejects_thin_obstacle_between_endpoints(native_admission):
    from rm27_sim.integration.visual_landmark import admit_native_landmark
    plant,scene,field = native_admission
    # Compose an actual thin box into this private test model. Neither route
    # endpoint intersects it; a sampled trajectory could skip the obstacle.
    root = ET.parse(field).getroot()
    ET.SubElement(root.find('worldbody'),'geom',name='thin_native_obstacle',
                  type='box',pos='1 0 2.12',size='.001 .1 .001')
    plant.model = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    plant.data = mujoco.MjData(plant.model)
    mujoco.mj_forward(plant.model,plant.data)
    masks = plant.model.geom_contype.copy()
    with pytest.raises(ValueError,match='corridor intersects'):
        admit_native_landmark(plant,scene,1.)
    np.testing.assert_array_equal(plant.model.geom_contype,masks)


def test_native_admission_refines_clear_diagonal_corner_without_shrinking_margin(native_admission):
    from rm27_sim.integration.visual_landmark import admit_native_landmark
    plant,scene,field = native_admission
    root = ET.parse(field).getroot()
    ET.SubElement(root.find('worldbody'),'geom',name='clear_diagonal_corner',
                  type='box',pos='1 .14 2.26',size='.001 .001 .001')
    plant.model = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    plant.data = mujoco.MjData(plant.model)
    mujoco.mj_forward(plant.model,plant.data)
    state = _integration_state(plant.model,plant.data)
    result = admit_native_landmark(plant,scene,1.)
    corridor = result['approach_corridor']
    assert corridor['clear'] and corridor['margin_m'] == .15
    assert corridor['refined_candidates'] == 1
    assert corridor['minimum_refined_center_distance_m'] > .15
    np.testing.assert_array_equal(_integration_state(plant.model,plant.data),state)


@pytest.mark.parametrize('start,end,expected', [
    ([-2,0,0], [2,0,0], 0.),
    ([-2,1.1,1.1], [2,1.1,1.1], math.sqrt(.02)),
    ([1.3,1.4,0], [2,2,0], .5),
    ([1.3,1.4,0], [1.3,1.4,0], .5),
    ([0,1.15,-2], [0,1.15,2], .15),
])
def test_continuous_segment_clearance_handles_corners_endpoints_and_parallel_axes(start,end,expected):
    from rm27_sim.integration.visual_landmark import _segment_aabb_distance
    actual = _segment_aabb_distance(np.array(start,float), np.array(end,float),
                                    np.array([-1,-1,-1]), np.array([1,1,1]))
    assert actual == pytest.approx(expected, abs=1e-12)


def test_native_admission_rejects_airframe_larger_than_clearance(native_admission):
    from rm27_sim.integration.visual_landmark import admit_native_landmark
    plant,scene,field = native_admission
    root = ET.parse(field).getroot()
    root.find("worldbody/body[@name='drone_1']/geom").set('size','.2')
    plant.model = mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    plant.data = mujoco.MjData(plant.model)
    mujoco.mj_forward(plant.model,plant.data)
    masks = plant.model.geom_contype.copy()
    with pytest.raises(ValueError,match='Airframe collider radius'):
        admit_native_landmark(plant,scene,1.)
    np.testing.assert_array_equal(plant.model.geom_contype,masks)


@pytest.mark.parametrize('field,value,reason', [
    ('clock_domain', 'rk_monotonic', 'incompatible_source_clock'),
    ('timestamp_semantic', 'receipt_time', 'incompatible_source_clock'),
    ('source_kind', 'usb', 'incompatible_source_clock'),
    ('stream_id', True, 'invalid_source_identity'),
    ('source_sequence', -1, 'invalid_source_identity'),
    ('timestamp_ns', 10., 'invalid_source_identity'),
])
def test_typed_measurement_rejects_incompatible_source_provenance(field, value, reason):
    result = observation()
    result['metadata'][field] = value
    measured, rejected = admit_measurement(result, 10.1, .3, CameraConfig())
    assert measured is None and rejected == reason
    assert measured_pixel(result, 10.1, .3, CameraConfig()) is None


@pytest.mark.parametrize('result', [False, 7, [], {}, {'metadata': None},
    {'metadata': {}, 'estimate': None}])
def test_malformed_observation_holds_without_fabricating_pixel(result):
    controller, observer = policy()
    observer.next = result
    position, yaw = controller.setpoint(10.04, navigation(10.04))
    assert position == [0., 0., -2.6] and yaw == 0.
    events = [json.loads(line) for line in controller.log.getvalue().splitlines()]
    assert events[-2]['pixel'] is None
    assert events[-2]['rejection_reason'] == 'malformed_observation'
    assert events[-1]['command_expires_at_simulation_ns'] is None


@pytest.mark.parametrize('pixel', [(float('nan'), 20.), (-1., 20.), (640., 20.),
                                  (20., 480.), (True, 20.), ('20', 20.)])
def test_typed_measurement_requires_finite_in_bounds_image_coordinates(pixel):
    result = observation(pixel=pixel)
    measurement, reason = admit_measurement(result, 10.1, .3, CameraConfig())
    assert measurement is None and reason == 'invalid_pixel'


@pytest.mark.parametrize('field,value', [('fourcc', 'BGR3'), ('width', 1280), ('height', 720)])
def test_typed_measurement_rejects_source_image_frame_mismatch(field, value):
    result = observation()
    result['metadata']['format'][field] = value
    assert admit_measurement(result, 10.1, .3, CameraConfig())[1] == 'incompatible_image_frame'


@pytest.mark.parametrize('field,value', [('quaternion', [0., 0., 0., 0.]),
    ('quaternion', [float('nan'), 0., 0., 0.]), ('estimator_flags', 0),
    ('local_time', 9.), ('attitude_time', 10.01), ('source_timing', {}),
    ('local_position', None), ('heartbeat_time', None)])
def test_source_estimator_is_validated_at_image_timestamp(field, value):
    controller, observer = policy()
    observer.next = observation(pixel=(400., 239.5))
    observer.next['telemetry'][field] = value
    _, yaw = controller.setpoint(10.04, navigation(10.04))
    assert yaw == 0.
    assert controller.summary['rejection_reasons'] == {'invalid_source_estimator': 1}
    assert controller.last_measurement is None


def test_source_estimator_fresh_at_receipt_cannot_substitute_for_capture_attitude():
    controller, observer = policy()
    observer.next = observation(pixel=(400., 239.5))
    observer.next['telemetry'] = navigation(10.04)
    controller.setpoint(10.04, navigation(10.04))
    assert controller.summary['rejection_reasons'] == {'invalid_source_estimator': 1}


@pytest.mark.parametrize('telemetry', [None, {}, {'quaternion': [1., 0., 0., 0.]},
                                      navigation(9.), navigation(10.05)])
def test_invalid_current_estimator_holds_visual_command(telemetry):
    controller, observer = policy()
    observer.next = observation(pixel=(400., 239.5))
    position, yaw = controller.setpoint(10.04, telemetry)
    assert position == [0., 0., -2.6] and yaw == 0.
    assert controller.summary['accepted_measurements'] == 1
    event = json.loads(controller.log.getvalue().splitlines()[-1])
    assert event['hold_reason'] == 'invalid_current_estimator'
    assert event['command_expires_at_simulation_ns'] == 10_300_000_000


def test_target_loss_expiry_and_reacquisition_preserve_measurement_identity():
    controller, observer = policy()
    observer.next = observation(pixel=(400., 239.5))
    _, yaw = controller.setpoint(10.04, navigation(10.04))
    accepted = controller.last_measurement
    assert accepted.identity == (0, 1) and accepted.pixel == (400., 239.5)
    assert accepted.expires_at_ns == 10_300_000_000
    observer.next = observation(sequence=2, timestamp_ns=10_080_000_000)
    observer.next['estimate']['pixel_measurement']['valid'] = False
    _, missing_yaw = controller.setpoint(10.08, navigation(10.08))
    assert missing_yaw == yaw and controller.last_measurement is None
    assert json.loads(controller.log.getvalue().splitlines()[-2])['pixel'] is None
    observer.next = observation(sequence=3, timestamp_ns=10_120_000_000, pixel=(200., 239.5))
    _, recovered = controller.setpoint(10.12, navigation(10.12))
    assert recovered < missing_yaw and controller.last_measurement.identity == (0, 3)
    _, expired = controller.setpoint(10.5, navigation(10.5))
    assert expired == recovered
    event = json.loads(controller.log.getvalue().splitlines()[-1])
    assert event['command_expires_at_simulation_ns'] == 10_420_000_000
    assert event['hold_reason'] == 'observation_unavailable_or_expired'
    assert event['command_frame'] == 'local_ned'
    assert event['yaw_unit'] == 'rad' and event['position_unit'] == 'm'


def test_heading_ignores_scene_truth_and_camera_world_pose():
    baseline, baseline_observer = policy()
    poisoned, poisoned_observer = policy()

    class EvaluationOnly(dict):
        def __getitem__(self, key):
            raise AssertionError('Heading control accessed evaluation-only scene truth')

    poisoned.scene = EvaluationOnly()
    baseline_observer.next = observation(pixel=(400., 239.5))
    poisoned_observer.next = observation(pixel=(400., 239.5))
    poisoned_observer.next['metadata']['camera'] = {
        'position_world_m': [1e9, -1e9, 1e9],
        'R_world_from_camera': [[0., 0., 0.]] * 3,
    }
    poisoned_observer.next['truth_target_position'] = [float('nan')] * 3
    expected = baseline.setpoint(10.04, navigation(10.04))
    actual = poisoned.setpoint(10.04, navigation(10.04))
    assert actual == expected
    assert poisoned.summary['localization'] == 'truth-generated ODOMETRY fused by PX4; not VIO'


def test_scene_truth_cannot_replace_missing_visual_measurement():
    controller, observer = policy()
    observer.next = observation(pixel=(400., 239.5))
    observer.next['estimate']['pixel_measurement']['valid'] = False
    observer.next['truth_target_position'] = [3., 0., 2.608]
    position, yaw = controller.setpoint(10.04, navigation(10.04))
    assert position == [0., 0., -2.6] and yaw == 0.
    assert controller.summary['accepted_measurements'] == 0
    assert controller.last_measurement is None
