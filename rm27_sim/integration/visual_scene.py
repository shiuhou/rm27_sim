"""Private, source-verified scene setup for non-contact visual-heading experiments."""
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .field import current_field, expanded_root
from rm27_sim.paths import ROOT
from rm27_sim.replay.onboard_camera import CameraConfig


SUPPORT_NAME = 'visual_setup_temporary_support'
BEACON_NAME = 'simulation_fixture_green_beacon'


def _hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f'{name} must be a finite three-vector')
    return result


def _verify_source(directory, expected_scene_sha256):
    summary = json.loads((directory / 'summary.json').read_text())
    scene = directory / 'scene.xml'
    if (summary.get('status') != 'PASS' or summary.get('passed') is not True or
            summary.get('scene_sha256') != expected_scene_sha256 or _hash(scene) != expected_scene_sha256):
        raise ValueError('Extracted scene does not match its verified source hash')
    field_path, field_config, manifest = current_field(config=ROOT / summary['config']['field_config'])
    if manifest['runtime_hashes'] != summary['source_runtime_sha256']:
        raise ValueError('Extracted scene uses a different current-field manifest')
    for relative, info in summary['copied_assets'].items():
        path = (directory / relative).resolve()
        if directory not in path.parents or _hash(path) != info['sha256']:
            raise ValueError(f'Extracted scene asset changed: {relative}')
    for name, digest in (summary.get('aircraft') or {}).get('source_sha256', {}).items():
        if _hash(name) != digest:
            raise ValueError(f'Aircraft source changed: {name}')
    root = ET.parse(scene).getroot()
    declared = {(directory / name).resolve() for name in summary['copied_assets']}
    for element in root.iter():
        if element.get('file') and (directory / element.get('file')).resolve() not in declared:
            raise ValueError('Scene references an asset absent from its verified manifest')
    return summary, field_path, field_config


def remove_support(model, data):
    """Retire the setup fixture without writing any physical or firmware state.

    Group 5 is already excluded by the PX4 downward range adapter. The caller
    must first verify lift clearance; this operation is not a takeoff controller.
    """
    identifier = model.geom(SUPPORT_NAME).id
    top = model.geom_pos[identifier, 2] + model.geom_size[identifier, 2]
    bottom = data.site_xpos[model.site('drone_1_bottom').id, 2]
    if bottom <= top + .05:
        raise ValueError('Temporary support requires at least 5 cm of verified clearance')
    model.geom_contype[identifier] = model.geom_conaffinity[identifier] = 0
    model.geom_rgba[identifier, 3] = 0
    model.geom_group[identifier] = 5
    return dict(geom=SUPPORT_NAME, simulation_time_s=float(data.time),
                aircraft_bottom_clearance_m=float(bottom - top),
                state_mutation=False, collision_enabled=False, visible=False)


def prepare_scene(source_directory, output, *, expected_scene_sha256, camera_config,
                  initial_yaw_degrees=0., lift_height_m=.6, start_mode='temporary_platform',
                  fixture_position_world_m=(1.96762405, -1.1366742002250159, 4.368),
                  fixture_front_normal_world=(-1., 0., 0.), fixture_radius_m=.07, preview=False):
    """Compose one exclusive XML/MJB from an existing verified 2027 extraction.

    The original model and its byte-identical packaged assets stay read-only.
    Added beacon/support are explicitly software fixtures, not native-field or
    physical-camera qualification. Hangar-top setup also changes the initial
    active aircraft height. Runtime flight never resets its pose here.
    """
    directory, output = Path(source_directory).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    if directory == output or directory in output.parents:
        raise ValueError('Output must be outside the preserved extracted scene')
    camera = CameraConfig(**camera_config)
    if start_mode not in ('temporary_platform', 'hangar_top'):
        raise ValueError('start_mode must be temporary_platform or hangar_top')
    for value, name, lower, upper in ((initial_yaw_degrees, 'initial yaw', -180., 180.),
                                    (lift_height_m, 'lift height', .1, 3. if start_mode == 'hangar_top' else 1.),
                                    (fixture_radius_m, 'fixture radius', .005, .2)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f'{name} must be finite and in [{lower}, {upper}]')
    center = _vector(fixture_position_world_m, 'fixture center')
    normal = _vector(fixture_front_normal_world, 'fixture front normal')
    if not np.isclose(np.linalg.norm(normal), 1., atol=1e-6):
        raise ValueError('fixture front normal must have unit length')
    baseline, field_path, field_config = _verify_source(directory, expected_scene_sha256)
    if field_path.parent == output or field_path.parent in output.parents:
        raise ValueError('Output must be outside the original field assets')
    root = expanded_root(directory / 'scene.xml')
    world = root.find('worldbody')
    body = world.find("body[@name='drone_1']")
    if body is None or body.find("site[@name='drone_1_bottom']") is None:
        raise ValueError('Extracted scene must contain the active aircraft and bottom site')
    if any(element.get('name') in (SUPPORT_NAME, BEACON_NAME, camera.name) for element in root.iter()):
        raise ValueError('Scene already contains a setup fixture or the requested camera')
    position = _vector(np.fromstring(body.get('pos', ''), sep=' '), 'initial position')
    bottom = _vector(np.fromstring(body.find("site[@name='drone_1_bottom']").get('pos', ''), sep=' '), 'bottom site')
    if bottom[2] >= 0:
        raise ValueError('Aircraft bottom site must be below the centre of mass')
    yaw = np.radians(initial_yaw_degrees)
    support_size, support_quat = np.array([.18, .18, .02]), '1 0 0 0'
    support_provenance = 'temporary setup platform; remove after verified free-flight clearance'
    if start_mode == 'hangar_top':
        from .field_subset import _pose
        dock_name = baseline.get('aircraft', {}).get('dock_body')
        dock = world.find(f"body[@name='{dock_name}']")
        if dock is None:
            raise ValueError('Hangar-top start requires the verified native dock')
        dock_position, dock_rotation = _pose(dock)
        if not np.allclose(dock_rotation[2], [0, 0, 1], atol=1e-10):
            raise ValueError('Hangar-top start requires an upright dock')
        boxes = dock.findall("geom[@type='box']")
        sizes = np.array([_vector(np.fromstring(g.get('size', ''), sep=' '), 'dock box size') for g in boxes])
        centers = np.array([_pose(g)[0] for g in boxes])
        if (len(boxes) < 5 or np.any(sizes <= 0) or
                any(not np.allclose(_pose(g)[1], np.eye(3), atol=1e-10) for g in boxes)):
            raise ValueError('Hangar-top start requires the reviewed axis-aligned tray boxes')
        slots = [dock.find(f"site[@name='{dock_name}_slot_{i}']") for i in range(1, 5)]
        if any(s is None for s in slots):
            raise ValueError('Hangar-top start requires four native slot sites')
        slot_positions = np.array([_pose(s)[0] for s in slots])
        spacing = [np.unique(slot_positions[:, axis]) for axis in (0, 1)]
        if any(len(values) != 2 for values in spacing):
            raise ValueError('Hangar-top start requires the reviewed two-by-two slot layout')
        # Fill only slot 1, from its original floor to the top of the rim. The
        # insert is a declared simulation fixture, not new native CAD geometry.
        top = float(np.max(centers[:, 2] + sizes[:, 2]))
        floor = float(slot_positions[0, 2])
        wall_half_width = float(np.min(sizes[:, :2]))
        support_size = np.array([float(np.diff(values)[0]/2-wall_half_width) for values in spacing] + [(top-floor)/2])
        if np.any(support_size <= 0):
            raise ValueError('Hangar-top insert has no positive free cell volume')
        position = dock_position + dock_rotation @ slot_positions[0]
        position[2] = dock_position[2] + top - bottom[2] + .001
        body.set('pos', ' '.join(map(str, position)))
        support_quat = dock.get('quat', '1 0 0 0')
        support_provenance = 'simulation insert fills native slot 1 to its highest rim; replace when new hangar arrives'
    body.set('quat', f'{np.cos(yaw / 2):.15g} 0 0 {np.sin(yaw / 2):.15g}')
    attributes = camera.xml_attributes('drone_1')
    attributes.pop('body')
    ET.SubElement(body, 'camera', **attributes)
    for index in range(1, 5):
        vehicle = world.find(f"body[@name='drone_{index}']")
        if vehicle is not None:
            for geom in vehicle.iter('geom'):
                geom.set('group', '5')
    support_top = float(position[2] + bottom[2] - .001)
    ET.SubElement(world, 'geom', name=SUPPORT_NAME, type='box', quat=support_quat,
                  pos=f'{position[0]} {position[1]} {support_top - support_size[2]}',
                  size=' '.join(map(str, support_size)),
                  rgba='.95 .65 .15 1', contype='1', conaffinity='1', group='0',
                  friction='.8 .01 .001', solref='.004 1')
    assets = root.find('asset')
    if assets is None:
        assets = ET.SubElement(root, 'asset')
    ET.SubElement(assets, 'material', name='simulation_fixture_beacon_green',
                  rgba='0 1 0 1', emission='1', specular='0', shininess='0')
    ET.SubElement(world, 'geom', name=BEACON_NAME, type='sphere',
                  pos=' '.join(map(str, center)), size=str(fixture_radius_m),
                  material='simulation_fixture_beacon_green', contype='1', conaffinity='1', group='0')
    root.set('model', 'rm27_visual_heading_private_setup')
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    result = dict(passed=False, status='IN_PROGRESS', source_scene=str(directory / 'scene.xml'),
                  source_scene_sha256=expected_scene_sha256, source_runtime_sha256=baseline['source_runtime_sha256'],
                  field_configuration=field_config, mujoco_version=mujoco.__version__, code_sha256=_hash(__file__),
                  original_inputs_unchanged=False, initial_world_m=position.tolist(), start_mode=start_mode,
                  initial_yaw_degrees=initial_yaw_degrees,
                  hold_world_m=(position + [0, 0, lift_height_m]).tolist(),
                  support=dict(name=SUPPORT_NAME, top_world_z_m=support_top,
                               half_size_m=support_size.tolist(), provenance=support_provenance,
                               remove_after_liftoff=start_mode == 'temporary_platform'),
                  landmark=dict(name=BEACON_NAME, source_kind='simulation_fixture',
                                center_world_m=center.tolist(), front_normal_world=normal.tolist(),
                                radius_m=fixture_radius_m, native_field_qualification=False),
                  camera=camera_config, flight_control='NOT_RUN', rendering='NOT_RUN')
    native_map = ROOT / 'configs/base_target.json'
    if native_map.is_file():
        native = json.loads(native_map.read_text())
        if native.get('field_sha256') == baseline['source_runtime_sha256'].get('model.xml'):
            result['native_landmark'] = dict(center_world_m=native['marker_center_m'],
                                            front_normal_world=native['marker_normal'],
                                            radius_m=native['marker_radius_m'],
                                            mesh='visual_116 on blue_rail_carriage',
                                            source_configuration=str(native_map),
                                            configuration_sha256=_hash(native_map),
                                            illumination_state_modelled=False,
                                            purpose='separate native geometry provenance, not the configured fixture')
    try:
        scene = output / 'scene.xml'
        ET.ElementTree(root).write(scene, encoding='unicode')
        model = mujoco.MjModel.from_xml_path(str(scene))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        support = model.geom(SUPPORT_NAME).id
        # Conservative actual compiled AABBs establish setup/corridor clearance.
        rotations = data.geom_xmat.reshape(-1, 3, 3)
        centers = data.geom_xpos + np.einsum('nij,nj->ni', rotations, model.geom_aabb[:, :3])
        radii = np.einsum('nij,nj->ni', np.abs(rotations), model.geom_aabb[:, 3:])
        lo, hi = centers - radii, centers + radii
        vehicle_ids = [model.body(f'drone_{i}').id for i in range(1, 5)
                       if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'drone_{i}') >= 0]
        native = ~np.isin(model.geom_bodyid, vehicle_ids)
        native[[support, model.geom(BEACON_NAME).id]] = False
        native &= (model.geom_contype | model.geom_conaffinity) != 0
        overlap = native & np.all(hi >= lo[support], axis=1) & np.all(lo <= hi[support], axis=1)
        if start_mode == 'hangar_top':
            # Rotated tray/insert AABBs overlap despite nonpenetrating boxes;
            # refine only these broad-phase candidates with actual geometry.
            for geom in np.flatnonzero(overlap):
                overlap[geom] = mujoco.mj_geomDistance(model, data, support, int(geom), .001, None) < -1e-8
        if np.any(overlap) or data.ncon:
            raise ValueError('Setup support or initial aircraft intersects retained scene geometry')
        active = model.body('drone_1').id
        colliders = (model.geom_bodyid == active) & ((model.geom_contype | model.geom_conaffinity) != 0)
        actual_bottom = float(lo[colliders, 2].min())
        if actual_bottom < support_top or not np.isclose(actual_bottom, position[2] + bottom[2], atol=1e-6):
            raise ValueError('Aircraft bottom-site contract disagrees with its collision geometry')
        hold, destination = position + [0, 0, lift_height_m], center + normal
        corridor_lo, corridor_hi = np.minimum(hold, destination) - .15, np.maximum(hold, destination) + .15
        corridor = native & np.all(hi >= corridor_lo, axis=1) & np.all(lo <= corridor_hi, axis=1)
        result.update(support_geom_id=int(support), initial_contacts=int(data.ncon),
                      initial_collision_bottom_world_z_m=actual_bottom,
                      approach_corridor=dict(method='conservative compiled collision AABB; 0.15m swept centre margin',
                                             native_overlap_geoms=[model.geom(i).name for i in np.flatnonzero(corridor)],
                                             clear=not bool(np.any(corridor))),
                      scene=str(scene), scene_sha256=_hash(scene), scene_geoms=model.ngeom)
        compiled = output / 'scene.mjb'
        mujoco.mj_saveModel(model, str(compiled))
        result.update(compiled_model=str(compiled), compiled_model_sha256=_hash(compiled),
                      compiled_bytes=compiled.stat().st_size)
        if preview:
            from PIL import Image
            preview_data = mujoco.MjData(model)
            joint = model.joint('drone_1_free').id
            preview_data.qpos[model.jnt_qposadr[joint] + 2] += lift_height_m
            mujoco.mj_forward(model, preview_data)
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, camera.width)
            model.vis.global_.offheight = max(model.vis.global_.offheight, camera.height)
            option = mujoco.MjvOption()
            option.geomgroup[5] = 1
            fixture_id = model.geom(BEACON_NAME).id
            with mujoco.Renderer(model, height=camera.height, width=camera.width,
                                  max_geom=max(10000, model.ngeom + model.nsite + model.nbody + 1000)) as renderer:
                for name, group in (('fixture_onboard', 0), ('native_only_onboard', 4)):
                    model.geom_group[fixture_id] = group
                    renderer.update_scene(preview_data, camera=camera.name, scene_option=option)
                    rgb = renderer.render()
                    Image.fromarray(rgb).save(output / f'{name}.png')
                model.geom_group[fixture_id] = 0
            result.update(rendering='PASS', previews=dict(
                state='private static hold-pose diagnostic; no physics or flight acceptance',
                fixture='fixture_onboard.png', native_only='native_only_onboard.png'))
        checked, _, _ = _verify_source(directory, expected_scene_sha256)
        if checked != baseline:
            raise ValueError('Verified scene lineage changed during composition')
        result.update(passed=True, status='PASS', original_inputs_unchanged=True)
    except BaseException as exc:
        result.update(status='FAIL', failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        result['elapsed_wall_s'] = time.monotonic() - started
        (output / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result
