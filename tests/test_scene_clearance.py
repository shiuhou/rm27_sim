"""Independent geometric queries; no flight, controller, or physics integration."""
import time
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from rm27_sim.simulation.clearance import SceneClearance


def scene(*, aircraft='drone', carriage=True, extra_body=''):
    obstacle = ('<body name="carriage" pos="0 0 .5"><joint name="rail" type="slide" axis="1 0 0"/>'
                '<geom name="obstacle" type="box" size=".2 .1 .1" mass="1"/></body>') if carriage else ''
    return mujoco.MjModel.from_xml_string(f'''<mujoco><compiler fusestatic="false"/>
      <worldbody>{obstacle}
        <geom name="plate" type="box" size="1 1 .1" pos="0 0 -.1"/>
        <body name="{aircraft}" pos="3 4 5"><freejoint name="flight"/>
          <geom name="shell" type="sphere" size=".05" pos="0 0 .2" mass=".1"/>
          <geom name="pad" type="sphere" size=".06" mass=".01"/>{extra_body}
        </body>
      </worldbody></mujoco>''')


def reference(position, *, contact_at=None):
    return SimpleNamespace(end=.04,
        contact_preview=None if contact_at is None else dict(earliest_window_s=contact_at),
        samples=lambda times: (np.tile(position, (len(times), 1)), np.zeros((len(times), 3)),
                               np.zeros((len(times), 3)), np.zeros((len(times), 3))))


def check(query, position, *, contact_at=None, now=0.):
    return query.check(reference(position, contact_at=contact_at), now, time.perf_counter()+2.)


@pytest.mark.parametrize('binding', ['name', 'id'])
def test_compiled_binding_freezes_explicit_scene_without_touching_live_state(binding, monkeypatch):
    model = scene()
    data = mujoco.MjData(model)
    qadr = int(model.jnt_qposadr[model.joint('flight').id])
    assert qadr == 1  # The aircraft is preceded by the carriage's coordinate.
    data.qpos[0] = 2.
    data.qpos[qadr:qadr+3] = [20., 30., 40.]
    data.qvel[:] = 7.
    data.time = 8.5
    fields = ('qpos', 'qvel', 'geom_xpos', 'geom_xmat', 'xpos', 'xmat', 'mocap_pos', 'mocap_quat')
    before = {name: getattr(data, name).copy() for name in fields}
    model_before = {name: getattr(model, name).copy() for name in ('geom_pos', 'geom_quat', 'qpos0')}

    def forbidden(*args):
        raise AssertionError('Clearance must never integrate or run full live dynamics')
    for name in ('mj_step', 'mj_forward', 'mj_integratePos'):
        monkeypatch.setattr(mujoco, name, forbidden)
    query = SceneClearance(model, ['pad'], ['plate'],
        aircraft_body='drone' if binding == 'name' else model.body('drone').id, static_scene_data=data)
    assert query.model is not model and query.data is not data
    assert query.qadr == 0
    assert query.static_context['scene_joint_qpos'] == (('rail', 0, (2.,)),)
    assert query.static_context['pose_source'] == 'EXPLICIT_SCENE_DATA'
    assert check(query, [0., 0., .3]) == (True, None)
    assert check(query, [2., 0., .3]) == (False, 'PREDICTED_BODY_OR_EARLY_CONTACT')
    for name in fields:
        np.testing.assert_array_equal(getattr(data, name), before[name])
    for name in model_before:
        np.testing.assert_array_equal(getattr(model, name), model_before[name])
    assert data.time == 8.5
    data.qpos[0] = 0.
    assert check(query, [2., 0., .3]) == (False, 'PREDICTED_BODY_OR_EARLY_CONTACT')


@pytest.mark.parametrize('broadphase', [False, True])
def test_registered_query_world_matches_equivalent_scene_and_keeps_aircraft_local(broadphase):
    model = scene()
    data = mujoco.MjData(model)
    data.qpos[0] = 2.
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    translation = np.array([3., -1., 2.])
    query = SceneClearance(model, ['pad'], ['plate'], aircraft_body='drone', static_scene_data=data,
                           query_world_from_source=(rotation, translation), broadphase=broadphase)
    equivalent = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="plate" type="box" size="1 1 .1" pos="3 -1 1.9"/>
      <geom name="obstacle" type="box" size=".2 .1 .1" pos="3 1 2.5" euler="0 0 90"/>
      <body name="drone"><freejoint/>
        <geom name="shell" type="sphere" size=".05" pos="0 0 .2" mass=".1"/>
        <geom name="pad" type="sphere" size=".06" mass=".01"/>
      </body></worldbody></mujoco>''')
    expected = SceneClearance(equivalent, ['pad'], ['plate'], aircraft_body='drone', broadphase=broadphase)
    for position, clear in (([3., 1.18, 2.3], False), ([3.18, 1., 2.3], True), ([0., 0., 3.], True)):
        actual = check(query, position)
        assert actual == check(expected, position)
        assert actual[0] is clear
    for name in ('shell', 'pad'):
        np.testing.assert_array_equal(query.model.geom(name).pos, model.geom(name).pos)
    frozen = query.static_context['query_world_from_source']
    rotation[:] = 0.
    translation[:] = 100.
    assert frozen == (((0., -1., 0.), (1., 0., 0.), (0., 0., 1.)), (3., -1., 2.))
    with pytest.raises(TypeError):
        query.static_context['query_world_from_source'] = None


def test_legacy_mjb_default_and_compiled_queries_keep_contact_allowance(tmp_path):
    model = scene(aircraft='uav', carriage=False)
    path = tmp_path/'legacy.mjb'
    mujoco.mj_saveModel(model, str(path))
    legacy = SceneClearance(path, ['pad'], ['plate'])
    compiled = SceneClearance(model, ['pad'], ['plate'])
    assert legacy.static_context['pose_source'] == 'LEGACY_MJB_DEFAULTS'
    for query in (legacy, compiled):
        assert check(query, [0., 0., .3]) == (True, None)
        assert check(query, [0., 0., .04], contact_at=.02) == (False, 'PREDICTED_BODY_OR_EARLY_CONTACT')
        assert check(query, [0., 0., .04], contact_at=.02, now=.02) == (True, None)
    np.testing.assert_array_equal(legacy.model.geom_pos, compiled.model.geom_pos)
    np.testing.assert_array_equal(legacy.model.geom_quat, compiled.model.geom_quat)


def test_rigid_child_collision_moves_with_aircraft_and_articulated_child_is_rejected():
    child = '<body name="arm" pos=".5 0 0"><geom name="tip" type="sphere" size=".1" mass=".01"/></body>'
    model = scene(carriage=False, extra_body=child)
    query = SceneClearance(model, ['pad'], ['plate'], aircraft_body='drone')
    assert query.model.geom('tip').bodyid == query.body
    np.testing.assert_allclose(query.model.geom('tip').pos, [.5, 0., 0.], atol=1e-14)
    assert check(query, [.4, 0., .09], contact_at=0.) == (False, 'PREDICTED_BODY_OR_EARLY_CONTACT')
    articulated = scene(carriage=False, extra_body=child.replace('<geom', '<joint type="hinge"/><geom'))
    with pytest.raises(ValueError, match='rigid free-joint aircraft'):
        SceneClearance(articulated, [], [], aircraft_body='drone', static_scene_data=mujoco.MjData(articulated))


def test_compiled_scene_requires_matching_explicit_pose_and_valid_world_registration():
    model = scene()
    data = mujoco.MjData(model)
    with pytest.raises(ValueError, match='explicit static scene data'):
        SceneClearance(model, [], [], aircraft_body='drone')
    with pytest.raises(ValueError, match='belong to the supplied source model'):
        SceneClearance(model, [], [], aircraft_body='drone', static_scene_data=mujoco.MjData(scene()))
    with pytest.raises(ValueError, match='rigid free-joint aircraft'):
        SceneClearance(model, [], [], aircraft_body='carriage', static_scene_data=data)
    for rotation, translation in ((np.diag([1., 1., -1.]), np.zeros(3)),
                                   (np.eye(3), [0., float('nan'), 0.])):
        with pytest.raises(ValueError, match='proper rotation and translation'):
            SceneClearance(model, [], [], aircraft_body='drone', static_scene_data=data,
                           query_world_from_source=(rotation, translation))
    data.qpos[0] = float('nan')
    with pytest.raises(ValueError, match='Static scene pose must be finite'):
        SceneClearance(model, [], [], aircraft_body='drone', static_scene_data=data)
