"""Native field corridor for the ASM2 visual mission, with original terrain.

This composes geometry only. The caller owns the declared takeoff pose, named
joint bindings, free-flight timestep, camera, and simulation execution.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from .field import current_field, expanded_root
from .field_subset import _pose, _vertices
from rm27_sim.paths import ROOT


ROUTE_BOUNDS = np.array([[8.25, -.55, -.55], [12.45, .55, 2.25]])
WHOLE_BODIES = ('blue_rail_carriage', 'blue_rail_support')
_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def _intersects(low, high, bounds):
    return bool(np.all(high >= bounds[0]) and np.all(low <= bounds[1]))


def _source_vertices(mesh):
    # Native parking visuals use OBJ; collision/field meshes use MuJoCo MSH.
    # Bounds need source vertices only, without re-triangulating either format.
    path = Path(mesh.get('file', ''))
    if path.suffix.lower() != '.obj' or mesh.get('vertex') is not None:
        return _vertices(mesh)
    rows = [line.split()[1:] for line in path.read_text().splitlines() if line.split()[:1] == ['v']]
    if not rows or any(len(row) != 3 for row in rows):
        raise ValueError(f'Native OBJ requires three-component vertices: {path}')
    inline = copy.deepcopy(mesh)
    inline.set('vertex', ' '.join(value for row in rows for value in row))
    return _vertices(inline)


def _select_region(source, bounds, whole_bodies):
    """Retain whole intersecting geometry, including boundary crossings/terrain."""
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError('Native corridor requires increasing finite 2x3 bounds')
    root = copy.deepcopy(source)
    world = root.find('worldbody')
    if world is None:
        raise ValueError('Native field has no worldbody')
    if set(whole_bodies) - {b.get('name') for b in world.findall('body')}:
        raise ValueError('Native field is missing a required complete body')
    meshes = {a.get('name'): a for a in root.findall('asset/mesh')}
    hfields = {a.get('name'): a for a in root.findall('asset/hfield')}
    vertices, retained_bounds = {}, {}
    counts = dict(source_geoms=len(list(world.iter('geom'))), retained_geoms=0,
                  crossing_retained=0, outside_removed=0, hfields_retained=0)

    def prune(parent, parent_pos, parent_rotation):
        for element in list(parent):
            if element.tag == 'body':
                if element.get('name') in whole_bodies:
                    continue
                if element.find('joint') is not None or element.find('freejoint') is not None:
                    raise ValueError('Native dynamic bodies must be retained complete')
                pos, rotation = _pose(element)
                prune(element, parent_pos + parent_rotation @ pos, parent_rotation @ rotation)
                if not list(element.iter('geom')):
                    parent.remove(element)
            elif element.tag == 'geom':
                kind = element.get('type', 'sphere')
                if kind == 'mesh':
                    name = element.get('mesh')
                    if name not in vertices:
                        vertices[name] = _source_vertices(meshes[name])
                    points = vertices[name]
                elif kind == 'box':
                    size = np.fromstring(element.get('size', ''), sep=' ')
                    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
                        raise ValueError('Native box has invalid size')
                    points = _CORNERS * size
                elif kind == 'hfield':
                    size = np.fromstring(hfields[element.get('hfield')].get('size', ''), sep=' ')
                    if size.shape != (4,) or not np.isfinite(size).all() or np.any(size <= 0):
                        raise ValueError('Native heightfield has invalid size')
                    points = _CORNERS * size[:3]
                    points[:, 2] = np.where(points[:, 2] < 0, -size[3], size[2])
                else:
                    raise ValueError(f'Unsupported native spatial geometry: {kind}')
                pos, rotation = _pose(element)
                points = (points @ rotation.T + pos) @ parent_rotation.T + parent_pos
                low, high = points.min(axis=0), points.max(axis=0)
                if not _intersects(low, high, bounds):
                    parent.remove(element)
                    counts['outside_removed'] += 1
                    continue
                if np.any(low < bounds[0]) or np.any(high > bounds[1]):
                    counts['crossing_retained'] += 1
                counts['hfields_retained'] += int(kind == 'hfield')
                retained_bounds[element.get('name')] = (low, high)

    prune(world, np.zeros(3), np.eye(3))
    # References in the current field are the retained rail servo/contact pair.
    # Fail on a dangling relation rather than silently dropping its behavior.
    names = {e.get('name') for e in world.iter() if e.get('name')}
    for section in ('actuator', 'contact', 'equality', 'sensor', 'tendon'):
        for element in root.findall(f'{section}/*'):
            for key in ('joint', 'site', 'body', 'body1', 'body2', 'geom', 'geom1', 'geom2'):
                if element.get(key) is not None and element.get(key) not in names:
                    raise ValueError(f'Native selection loses {section} reference: {element.get(key)}')
    assets = [e for section in root.findall('asset') for e in section]
    asset_ids = {id(e) for e in assets}
    needed = {kind: set() for kind in ('mesh', 'material', 'texture', 'hfield')}
    for element in root.iter():
        if id(element) not in asset_ids:
            for kind in needed:
                if element.get(kind):
                    needed[kind].add(element.get(kind))
    for element in assets:
        if element.tag == 'material' and element.get('name') in needed['material'] and element.get('texture'):
            needed['texture'].add(element.get('texture'))
    for section in root.findall('asset'):
        for element in list(section):
            if element.tag in needed and element.get('name') not in needed[element.tag]:
                section.remove(element)
    counts['retained_geoms'] = len(list(world.iter('geom')))
    return root, counts, retained_bounds


def compose_native_scene(aircraft_root, *, takeoff_xy=(9., 0.)):
    """Merge a verified aircraft XML tree with the pinned original field corridor.

    No input is mutated, file written, model compiled, or physics stepped.
    Geometry outside the declared corridor is omitted; this is not full-field
    collision coverage. The native moving carriage remains a DOF at q=0 with
    its original position servo, and the caller must record its actual state.
    """
    takeoff_xy = np.asarray(takeoff_xy, dtype=float)
    if takeoff_xy.shape != (2,) or not np.isfinite(takeoff_xy).all():
        raise ValueError('Native takeoff XY must contain two finite values')
    landing_bounds = np.stack((takeoff_xy - .25, takeoff_xy + .25))
    if np.any(landing_bounds[0] < ROUTE_BOUNDS[0, :2]) or np.any(landing_bounds[1] > ROUTE_BOUNDS[1, :2]):
        raise ValueError('Native landing region is outside the retained corridor')
    field, field_config, manifest = current_field()
    target_path = ROOT / 'configs/base_target.json'
    target = json.loads(target_path.read_text())
    if hashlib.sha256(field.read_bytes()).hexdigest() != target['field_sha256']:
        raise ValueError('Native target mapping does not match the current field')
    root, counts, retained_bounds = _select_region(expanded_root(field), ROUTE_BOUNDS, WHOLE_BODIES)
    landing_column = np.column_stack((landing_bounds, ROUTE_BOUNDS[:, 2]))
    landing_names = [geom.get('name') for geom in root.find('worldbody').iter('geom')
                     if geom.get('class') == 'collision' and geom.get('name') in retained_bounds
                     and _intersects(*retained_bounds[geom.get('name')], landing_column)]
    if not landing_names:
        raise ValueError('Native takeoff has no retained collision surface')
    aircraft = copy.deepcopy(aircraft_root)
    body = aircraft.find('worldbody/body')
    if body is None or body.find('freejoint') is None or len(aircraft.findall('worldbody/body')) != 1:
        raise ValueError('Native flight requires one aircraft with a free joint')
    joint = body.find('freejoint')
    joint.set('name', 'asm2_free')
    # The caller derives ground clearance from the compiled original colliders.
    body.set('pos', f'{takeoff_xy[0]} {takeoff_xy[1]} 0')
    existing = {(e.tag, e.get('name')) for e in root.iter() if e.get('name')}
    if existing & {(e.tag, e.get('name')) for e in aircraft.iter() if e.get('name')}:
        raise ValueError('Native field and aircraft have conflicting object names')
    root.find('worldbody').append(body)
    for section in ('asset', 'actuator', 'contact', 'sensor', 'equality', 'tendon'):
        for child in aircraft.findall(section):
            dest = root.find(section)
            if dest is None:
                dest = ET.SubElement(root, section)
            dest.extend(child)
    if aircraft.find('default') is not None:
        raise ValueError('Aircraft defaults require explicit native-field compatibility')
    if (option := aircraft.find('option')) is not None:
        root.find('option').attrib.update(option.attrib)
    root.set('model', 'rm27_asm2_native_visual_corridor')
    normal = np.asarray(target['marker_normal'], dtype=float)
    normal /= np.linalg.norm(normal)
    info = dict(field_path=str(field), field_source_commit=field_config['source_commit'],
                source_sha256={str(field.parent / name): value for name, value in manifest['runtime_hashes'].items()},
                target_mapping_sha256=hashlib.sha256(target_path.read_bytes()).hexdigest(),
                route_bounds_nwu_m=ROUTE_BOUNDS.tolist(), subset_counts=counts,
                takeoff_xy_m=takeoff_xy.tolist(), landing_bounds_xy_m=landing_bounds.tolist(),
                landing_geom_names=landing_names, aircraft_body=body.get('name'), aircraft_joint='asm2_free',
                carriage=dict(body=target['marker_motion']['body'], joint=target['marker_motion']['joint'],
                              actuator=target['marker_motion']['actuator'], position_m=0.,
                              scope='original position servo commanded to zero; no target motion experiment'),
                landmark=dict(name='visual_116', position_nwu_m=target['marker_center_m'],
                              front_normal_nwu=normal.tolist(), radius_m=target['marker_radius_m'],
                              provenance=target['provenance'], illumination_state_modelled=False))
    return root, info


def ground_reference(model, data, native_info):
    """Read native collision support and visible range surface without stepping.

    Direct per-geom intersection deliberately includes transparent collision
    geometry; the ordinary range ray follows the unchanged visible surfaces.
    """
    ids = [model.geom(name).id for name in native_info['landing_geom_names']]
    if any(not (model.geom_contype[g] or model.geom_conaffinity[g]) or model.geom_bodyid[g] != 0 for g in ids):
        raise ValueError('Landing surfaces must be static native collision geometry')
    direction = np.array([0., 0., -1.])

    def support(x, y):
        start = np.array([x, y, native_info['route_bounds_nwu_m'][1][2]])
        hits = []
        for geom in ids:
            kind = model.geom_type[geom]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                distance = mujoco.mj_rayMesh(model, data, geom, start, direction)
            elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
                distance = mujoco.mj_rayHfield(model, data, geom, start, direction)
            else:
                distance = mujoco.mju_rayGeom(data.geom_xpos[geom], data.geom_xmat[geom],
                                             model.geom_size[geom], start, direction, kind)
            if distance >= 0:
                hits.append((float(distance), geom))
        if not hits:
            raise ValueError('Native landing footprint has no collision support')
        distance, geom = min(hits)
        return dict(position_xy_m=[float(x), float(y)], ground_z_m=float(start[2] - distance),
                    geom_name=model.geom(geom).name)

    x, y = native_info['takeoff_xy_m']
    center = support(x, y)
    aircraft_body = model.body(native_info['aircraft_body']).id
    aircraft_ids = np.flatnonzero((model.geom_bodyid == aircraft_body) &
                                 ((model.geom_contype | model.geom_conaffinity) != 0))
    if not len(aircraft_ids):
        raise ValueError('Native ground placement requires aircraft collision geometry')
    footprints = []
    for geom in aircraft_ids:
        bounds = model.geom_aabb[geom]
        points = (bounds[:3] + _CORNERS * bounds[3:]) @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        footprints.append(points[:, :2])
    footprint = np.concatenate(footprints)
    footprint_bounds = np.stack((footprint.min(axis=0), footprint.max(axis=0)))
    # A center ray misses the native floor's narrow V seam. Maximize the actual
    # convex collider support beneath the finite aircraft footprint; neither the
    # mesh nor the vehicle is modified to obtain a flat replacement surface.
    supports = []
    for geom in ids:
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            points = model.mesh_vert[start:start + count]
        elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
            points = _CORNERS * model.geom_size[geom]
        else:
            raise ValueError('Finite-footprint takeoff support requires native convex meshes or boxes')
        points = points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        planes = ConvexHull(points).equations
        maximum = linprog([0., 0., -1.], A_ub=planes[:, :3], b_ub=-planes[:, 3],
                          bounds=[tuple(footprint_bounds[:, 0]), tuple(footprint_bounds[:, 1]), (None, None)],
                          method='highs')
        if maximum.status == 2:  # This whole collider does not intersect the footprint.
            continue
        if not maximum.success:
            raise ValueError(f'Native footprint support solve failed: {maximum.message}')
        supports.append((float(maximum.x[2]), geom, maximum.x.tolist()))
    if not supports:
        raise ValueError('Native aircraft footprint has no collision support')
    support_z, support_geom, support_point = max(supports)
    landing_bounds = np.asarray(native_info['landing_bounds_xy_m'])
    samples = [support(px, py) for px in np.linspace(*landing_bounds[:, 0], 5)
               for py in np.linspace(*landing_bounds[:, 1], 5)]
    support_low = min(s['ground_z_m'] for s in samples)
    support_high = max(support_z, max(s['ground_z_m'] for s in samples))
    landing_ids = []
    for geom in ids:
        # Exclude original basement panels beneath the actual walking surface.
        # Keep whole colliders intersecting the measured support-height envelope,
        # including adjacent triangles that an aircraft contact can straddle.
        bounds = model.geom_aabb[geom]
        points = (bounds[:3] + _CORNERS * bounds[3:]) @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        if points[:, 2].min() <= support_high and points[:, 2].max() >= support_low:
            landing_ids.append(geom)
    if not landing_ids:
        raise ValueError('Native landing support envelope contains no collision geometry')
    start = np.array([x, y, native_info['route_bounds_nwu_m'][1][2]])
    hit = np.array([-1], dtype=np.int32)
    distance = mujoco.mj_ray(model, data, start, direction, np.array([1, 1, 1, 1, 1, 0], np.uint8),
                            1, aircraft_body, hit)
    if distance < 0:
        raise ValueError('Native takeoff has no visible surface for the numerical range sensor')
    visible_z = float(start[2] - distance)
    return dict(ground_z_m=support_z, ground_geom_name=model.geom(support_geom).name,
                support_point_nwu_m=support_point, support_footprint_xy_m=footprint_bounds.tolist(),
                center_collision_ground_z_m=center['ground_z_m'], center_collision_geom_name=center['geom_name'],
                range_surface_z_m=visible_z, range_geom_name=model.geom(int(hit[0])).name,
                surface_difference_m=visible_z - support_z,
                center_surface_difference_m=visible_z - center['ground_z_m'],
                landing_geom_ids=landing_ids, sampled_support=samples)
