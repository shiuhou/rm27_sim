"""Admit the reviewed native green lens for a non-contact simulation route."""
import hashlib
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from .field import current_field
from .visual_scene import BEACON_NAME, SUPPORT_NAME
from rm27_sim.paths import ROOT


MAP_CONFIG = ROOT / 'configs/base_target.json'
CORRIDOR_MARGIN_M = .15


def _hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f'Native landmark {name} must be a finite three-vector')
    return result


def _segment_aabb_distance(start, end, lower, upper):
    """Exact Euclidean distance: minimize the piecewise quadratic on the segment.

    Slab crossings partition the segment into intervals with fixed closest box
    faces. Check each interval's quadratic minimum as well as its endpoints;
    this is continuous geometry, not a discretely sampled collision test.
    """
    delta = end - start
    cuts = [0., 1.]
    for axis in range(3):
        if delta[axis] != 0:
            cuts.extend(t for t in ((lower[axis]-start[axis])/delta[axis],
                                   (upper[axis]-start[axis])/delta[axis]) if 0 < t < 1)
    cuts = sorted(set(cuts))
    candidates = cuts.copy()
    for first, last in zip(cuts, cuts[1:]):
        midpoint = start + (first+last)/2 * delta
        outside = (midpoint < lower) | (midpoint > upper)
        squared_speed = float(np.dot(delta[outside], delta[outside]))
        if squared_speed > 0:
            boundary = np.where(midpoint < lower, lower, upper)
            minimum = -float(np.dot(delta[outside], (start-boundary)[outside])) / squared_speed
            candidates.append(float(np.clip(minimum, first, last)))
    points = start + np.asarray(candidates)[:, None] * delta
    offsets = np.maximum(lower-points, 0) + np.maximum(points-upper, 0)
    return float(np.linalg.norm(offsets, axis=1).min())


def admit_native_landmark(plant, scene, stand_off_m):
    """Verify map/corridor and retire only the separate fixture, at time zero.

    The returned metric destination uses the declared map and is not a visual
    range measurement. No mjData, native geometry, source or cache is written.
    A failing admission leaves even the private fixture unchanged.
    """
    if plant.data.time != 0:
        raise ValueError('Native landmark setup is allowed only at simulation time zero')
    if (isinstance(stand_off_m, bool) or not isinstance(stand_off_m, (int, float)) or
            not np.isfinite(stand_off_m) or not 1 <= stand_off_m <= 2):
        raise ValueError('Native stand-off must be finite and in [1, 2] metres')
    provenance = scene.get('native_landmark')
    if not isinstance(provenance, dict):
        raise ValueError('Scene lacks reviewed native-landmark provenance')
    if (Path(provenance.get('source_configuration', '')).resolve() != MAP_CONFIG.resolve() or
            _hash(MAP_CONFIG) != provenance.get('configuration_sha256')):
        raise ValueError('Reviewed native landmark configuration hash/path differs')
    config = json.loads(MAP_CONFIG.read_text())
    _, field_config, manifest = current_field(config=ROOT / config['field_config'])
    if (config.get('field_sha256') != manifest['runtime_hashes'].get('model.xml') or
            scene.get('source_runtime_sha256') != manifest['runtime_hashes']):
        raise ValueError('Native landmark does not match the verified current field')
    center = _vector(config['marker_center_m'], 'center')
    declared_normal = _vector(config['marker_normal'], 'normal')
    norm = float(np.linalg.norm(declared_normal))
    radius = config['marker_radius_m']
    if (norm < 1e-9 or isinstance(radius, bool) or not isinstance(radius, (int, float)) or
            not np.isfinite(radius) or not 0 < radius <= .2):
        raise ValueError('Native landmark normal/radius is invalid')
    for field, expected in (('center_world_m', center), ('front_normal_world', declared_normal)):
        if not np.allclose(_vector(provenance.get(field), field), expected, atol=1e-10, rtol=0):
            raise ValueError(f'Native landmark {field} differs from its reviewed configuration')
    if provenance.get('radius_m') != radius:
        raise ValueError('Native landmark radius differs from its reviewed configuration')
    model, data = plant.model, plant.data
    lens = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'visual_116')
    carriage = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'blue_rail_carriage')
    if (lens < 0 or carriage < 0 or model.geom_bodyid[lens] != carriage or
            model.geom_type[lens] != mujoco.mjtGeom.mjGEOM_MESH or
            model.mesh(int(model.geom_dataid[lens])).name != 'visual_116'):
        raise ValueError('Compiled scene lacks the original native visual_116 green-lens geometry')
    rail = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'blue_base_slide')
    if rail < 0 or abs(data.qpos[model.jnt_qposadr[rail]]) > 1e-9:
        raise ValueError('Native landmark map requires the original zero-position carriage')
    normal = declared_normal / norm
    goal = center + normal * stand_off_m
    start = _vector(scene['hold_world_m'], 'hold point')
    rotations = data.geom_xmat.reshape(-1, 3, 3)
    centers = data.geom_xpos + np.einsum('nij,nj->ni', rotations, model.geom_aabb[:, :3])
    radii = np.einsum('nij,nj->ni', np.abs(rotations), model.geom_aabb[:, 3:])
    lower = centers - radii - CORRIDOR_MARGIN_M
    upper = centers + radii + CORRIDOR_MARGIN_M
    vehicles = [model.body(f'drone_{index}').id for index in range(1, 5)]
    native = ((model.geom_contype | model.geom_conaffinity) != 0) & ~np.isin(model.geom_bodyid, vehicles)
    fixture = model.geom(BEACON_NAME).id
    native[[fixture, model.geom(SUPPORT_NAME).id]] = False
    # Verify that an orientation-independent sphere encloses every active
    # airframe collider before using the declared centre-clearance radius.
    airframe = np.flatnonzero((model.geom_bodyid == vehicles[0]) &
                             ((model.geom_contype | model.geom_conaffinity) != 0))
    if not len(airframe):
        raise ValueError('Active airframe has no colliders to bound')
    signs = np.array(list(itertools.product((-1., 1.), repeat=3)))
    airframe_radius = 0.
    for identifier in airframe:
        corners = ((signs * model.geom_aabb[identifier, 3:]) @ rotations[identifier].T +
                   centers[identifier] - data.xpos[vehicles[0]])
        airframe_radius = max(airframe_radius, float(np.linalg.norm(corners, axis=1).max()))
    if airframe_radius > CORRIDOR_MARGIN_M:
        raise ValueError('Airframe collider radius exceeds the declared corridor margin')
    # Expanded slabs cheaply select possible collisions. Their square corners
    # overestimate a spherical clearance; refine only those candidates below.
    delta = goal - start
    enter, leave = np.zeros(model.ngeom), np.ones(model.ngeom)
    valid = native.copy()
    for axis in range(3):
        if abs(delta[axis]) < 1e-12:
            valid &= (start[axis] >= lower[:, axis]) & (start[axis] <= upper[:, axis])
        else:
            first = (lower[:, axis] - start[axis]) / delta[axis]
            second = (upper[:, axis] - start[axis]) / delta[axis]
            enter = np.maximum(enter, np.minimum(first, second))
            leave = np.minimum(leave, np.maximum(first, second))
    candidates = np.flatnonzero(valid & (enter <= leave))
    distances = {int(identifier): _segment_aabb_distance(
        start, goal, centers[identifier]-radii[identifier], centers[identifier]+radii[identifier])
        for identifier in candidates}
    blocked = [identifier for identifier, distance in distances.items()
               if distance <= CORRIDOR_MARGIN_M + 1e-10]
    if len(blocked):
        names = [model.geom(int(identifier)).name for identifier in blocked[:8]]
        raise ValueError(f'Native approach corridor intersects {len(blocked)} conservative collider bounds: {names}')
    previous = dict(group=int(model.geom_group[fixture]), contype=int(model.geom_contype[fixture]),
                    conaffinity=int(model.geom_conaffinity[fixture]))
    model.geom_group[fixture] = 4
    model.geom_contype[fixture] = model.geom_conaffinity[fixture] = 0
    return dict(landmark=dict(name='visual_116', source_kind='native_field',
                center_world_m=center.tolist(), front_normal_world=normal.tolist(), radius_m=radius,
                geometry=dict(geom='visual_116', mesh='visual_116', body='blue_rail_carriage'),
                source_configuration=str(MAP_CONFIG), configuration_sha256=provenance['configuration_sha256'],
                field_manifest_sha256=field_config['manifest_sha256'],
                illumination_state_modelled=bool(config.get('marker_illumination_state_modelled', False)),
                limitations=['Declared simulation geometry, not a physical field survey or camera calibration.',
                             'Native lens rendering does not validate physical illumination, exposure or optical response.']),
                goal_world_m=goal.tolist(),
                approach_corridor=dict(clear=True, native_overlap_geoms=[], native_colliders_checked=int(native.sum()),
                    start_world_m=start.tolist(), goal_world_m=goal.tolist(), margin_m=CORRIDOR_MARGIN_M,
                    method='expanded slab broad phase; exact segment-to-AABB Euclidean clearance refinement',
                    airframe_bounding_radius_m=airframe_radius, refined_candidates=len(candidates),
                    minimum_refined_center_distance_m=min(distances.values()) if distances else None,
                    length_m=float(np.linalg.norm(delta)),
                    scope='retained extracted scene; omitted remote terrain is not qualified'),
                setup_mutation=dict(name=BEACON_NAME, simulation_time_s=0., previous=previous,
                    group=4, contype=0, conaffinity=0, state_mutation=False,
                    visibility='hidden by the existing camera group-4 mask', native_geometry_mutated=False))
