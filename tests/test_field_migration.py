"""Native corridor geometry and ground reference; compile/forward only."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from rm27_sim.integration.field import expanded_root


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
