"""Independent conservative scene queries; never alter the physical model."""
import time
from types import MappingProxyType
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from rm27_contact_physics.control import oriented_frame


def _numbers(values):
    return ' '.join(format(float(value), '.17g') for value in np.asarray(values).ravel())


def _query_context(source, aircraft_body, static_scene_data, query_world_from_source, *, compiled):
    """Copy only the scene pose; aircraft truth is never a query initial state."""
    body = source.body(aircraft_body).id
    joints = np.flatnonzero(source.jnt_bodyid == body)
    if (body == 0 or len(joints) != 1 or source.jnt_type[joints[0]] != mujoco.mjtJoint.mjJNT_FREE
            or np.any((source.body_rootid == body) & (source.body_weldid != body))):
        raise ValueError('Clearance requires an explicitly bound rigid free-joint aircraft')
    aircraft_joint = int(joints[0])
    qadr = int(source.jnt_qposadr[aircraft_joint])
    if static_scene_data is not None and (
            not isinstance(static_scene_data, mujoco.MjData) or static_scene_data.model is not source):
        raise ValueError('Static scene data must belong to the supplied source model')
    if compiled and static_scene_data is None and (source.njnt > 1 or source.nmocap):
        raise ValueError('Compiled models with other moving bodies need explicit static scene data')
    data = mujoco.MjData(source)
    if static_scene_data is not None:
        data.qpos[:] = static_scene_data.qpos
        data.mocap_pos[:] = static_scene_data.mocap_pos
        data.mocap_quat[:] = static_scene_data.mocap_quat
    # Only non-aircraft poses are frozen. References supply every queried
    # aircraft pose, independently of the source's live physical state.
    data.qpos[qadr:qadr+7] = source.qpos0[qadr:qadr+7]
    if not np.isfinite(np.r_[data.qpos, data.mocap_pos.ravel(), data.mocap_quat.ravel()]).all():
        raise ValueError('Static scene pose must be finite')
    rotation, translation = ((np.eye(3), np.zeros(3)) if query_world_from_source is None
                             else query_world_from_source)
    rotation, translation = np.asarray(rotation, dtype=float), np.asarray(translation, dtype=float)
    if (rotation.shape != (3, 3) or translation.shape != (3,)
            or not np.isfinite(np.r_[rotation.ravel(), translation]).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0., atol=1e-9)
            or not np.isclose(np.linalg.det(rotation), 1., rtol=0., atol=1e-9)):
        raise ValueError('Query world registration requires a finite proper rotation and translation')
    scene_joints = []
    for joint in range(source.njnt):
        if joint == aircraft_joint:
            continue
        start = int(source.jnt_qposadr[joint])
        end = int(source.jnt_qposadr[joint+1]) if joint+1 < source.njnt else source.nq
        scene_joints.append((source.joint(joint).name, joint, tuple(float(v) for v in data.qpos[start:end])))
    context = MappingProxyType(dict(
        scope='FROZEN_NON_AIRCRAFT_GEOMETRY_NOT_FUTURE_OBSTACLE_MOTION',
        pose_source=('EXPLICIT_SCENE_DATA' if static_scene_data is not None else
                     'COMPILED_MODEL_DEFAULTS' if compiled else 'LEGACY_MJB_DEFAULTS'),
        aircraft_body_name=source.body(body).name, aircraft_body_id=body,
        aircraft_joint_id=aircraft_joint, aircraft_qpos_address=qadr,
        scene_joint_qpos=tuple(scene_joints),
        mocap_position=tuple(tuple(float(v) for v in row) for row in data.mocap_pos),
        mocap_quaternion=tuple(tuple(float(v) for v in row) for row in data.mocap_quat),
        query_world_from_source=(tuple(tuple(float(v) for v in row) for row in rotation),
                                 tuple(float(v) for v in translation))))
    mujoco.mj_kinematics(source, data)
    return data, body, rotation, translation, context


def _query_model(source, patch_names, source_data, aircraft_body, world_rotation, world_translation):
    """Preserve static geometry and enclose each aircraft collision category."""
    root = ET.Element('mujoco')
    asset = ET.SubElement(root, 'asset')
    world = ET.SubElement(root, 'worldbody')
    aircraft = ET.SubElement(world, 'body', name='uav')
    ET.SubElement(aircraft, 'freejoint', name='asm2_free')
    groups = {'query_shell': [], 'query_patch': []}
    meshes = set()
    source_vertices = {}
    for geom_id in np.flatnonzero((source.geom_contype | source.geom_conaffinity) != 0):
        name = source.geom(geom_id).name or f'geom_{geom_id}'
        geom_body = source.geom_bodyid[geom_id]
        is_aircraft = source.body_weldid[geom_body] == aircraft_body
        kind = mujoco.mjtGeom(int(source.geom_type[geom_id])).name.removeprefix('mjGEOM_').lower()
        if geom_body == aircraft_body:
            position, quaternion = source.geom_pos[geom_id], source.geom_quat[geom_id]
        else:
            geom_rotation = source_data.geom_xmat[geom_id].reshape(3, 3)
            if is_aircraft:  # Rigid child geometry belongs to the same aircraft.
                body_rotation = source_data.xmat[aircraft_body].reshape(3, 3)
                position = body_rotation.T @ (source_data.geom_xpos[geom_id]-source_data.xpos[aircraft_body])
                geom_rotation = body_rotation.T @ geom_rotation
            else:
                position = world_rotation @ source_data.geom_xpos[geom_id] + world_translation
                geom_rotation = world_rotation @ geom_rotation
            quaternion = Rotation.from_matrix(geom_rotation).as_quat(scalar_first=True)
        attributes = dict(name=name, type=kind, pos=_numbers(position), quat=_numbers(quaternion),
                          contype='1' if is_aircraft else '2', conaffinity='2' if is_aircraft else '1')
        if kind == 'mesh':
            mesh_id = int(source.geom_dataid[geom_id])
            first = source.mesh_vertadr[mesh_id]
            vertices = source.mesh_vert[first:first+source.mesh_vertnum[mesh_id]]
            if is_aircraft:
                group = 'query_patch' if name in patch_names else 'query_shell'
                groups[group].append(Rotation.from_quat(quaternion, scalar_first=True).apply(vertices)+position)
                continue
            mesh_name = f'query_mesh_{mesh_id}'
            if mesh_name not in meshes:
                ET.SubElement(asset, 'mesh', name=mesh_name, vertex=_numbers(vertices))
                meshes.add(mesh_name)
            attributes['mesh'] = mesh_name
        else:
            attributes['size'] = _numbers(source.geom_size[geom_id])
        ET.SubElement(aircraft if is_aircraft else world, 'geom', **attributes)
    for group, parts in groups.items():
        if not parts:
            continue
        vertices = np.concatenate(parts)
        hull = ConvexHull(vertices)
        source_vertices[group] = dict(vertices=int(len(vertices)), hull_vertices=int(len(hull.vertices)),
                                      maximum_outside_m=float(np.max(vertices @ hull.equations[:, :3].T
                                                                    + hull.equations[:, 3])))
        ET.SubElement(asset, 'mesh', name=group, vertex=_numbers(vertices[hull.vertices]))
        ET.SubElement(aircraft, 'geom', name=group, type='mesh', mesh=group, contype='1', conaffinity='2')
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')), source_vertices


class SceneClearance:
    def __init__(self, model_path, patch_names, plate_names, *, broadphase=True,
                 aircraft_body='uav', static_scene_data=None, query_world_from_source=None):
        """Build an independent query from an MJB path or an already compiled model.

        ``static_scene_data`` freezes the other bodies' qpos/mocap poses, using a
        private copy and kinematics only. It is required for compiled models with
        other moving bodies; legacy MJB calls retain their model-default poses.
        ``query_world_from_source=(R, t)`` maps scene geometry into the registered
        reference world once. Aircraft-local colliders remain local. No source
        model/data is mutated, and moving-obstacle prediction is not provided.
        """
        compiled = isinstance(model_path, mujoco.MjModel)
        source = model_path if compiled else mujoco.MjModel.from_binary_path(str(model_path))
        context = _query_context(source, aircraft_body, static_scene_data,
                                 query_world_from_source, compiled=compiled)
        source_data, source_body, rotation, translation, self.static_context = context
        self.model, self.enclosure = _query_model(source, set(patch_names), source_data,
                                                  source_body, rotation, translation)
        self.data = mujoco.MjData(self.model)
        self.patch_names, self.plate_names = set(patch_names) | {'query_patch'}, set(plate_names)
        self.body = self.model.body('uav').id
        self.qadr = int(self.model.jnt_qposadr[self.model.joint('asm2_free').id])
        self.broadphase = broadphase
        # This is a query model only. Its sole moving body starts at the
        # origin; geom_aabb is expressed in each compiled geom frame, including
        # the compiler's mesh transform. Do not apply mesh_pos/mesh_quat again.
        mujoco.mj_kinematics(self.model, self.data)
        rotations = self.data.geom_xmat.reshape(-1, 3, 3)
        boxes = self.model.geom_aabb.copy()
        mesh_bounds = {}
        for geom in np.flatnonzero(self.model.geom_type == mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(self.model.geom_dataid[geom])
            if mesh not in mesh_bounds:
                first, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
                vertices = self.model.mesh_vert[first:first+count]
                mesh_bounds[mesh] = vertices.min(axis=0), vertices.max(axis=0)
            low, high = mesh_bounds[mesh]
            low = np.minimum(low, boxes[geom, :3]-boxes[geom, 3:])
            high = np.maximum(high, boxes[geom, :3]+boxes[geom, 3:])
            boxes[geom] = np.r_[.5*(low+high), .5*(high-low)]
        centers = self.data.geom_xpos + np.einsum('nij,nj->ni', rotations, boxes[:, :3])
        radii = np.einsum('nij,nj->ni', np.abs(rotations), boxes[:, 3:])
        moving = self.model.geom_bodyid == self.body
        planes = self.model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        finite = ~moving & ~planes
        self._moving_lower = (centers[moving]-radii[moving]).min(axis=0)
        self._moving_upper = (centers[moving]+radii[moving]).max(axis=0)
        self._static_lower = centers[finite]-radii[finite]
        self._static_upper = centers[finite]+radii[finite]
        self._plane_origins = self.data.geom_xpos[planes].copy()
        self._plane_normals = rotations[planes, :, 2].copy()
        scale = max(1., float(np.max((np.abs(centers)+radii)[~planes])))
        # Outward inflation covers floating point mesh/AABB rounding; it only
        # retains extra narrowphase calls and does not change a contact gate.
        self._box_padding = 1e-6*scale + 2.*float(np.max(self.model.geom_margin, initial=0.))
        self._boxes_supported = bool(
            np.isfinite(np.r_[self._moving_lower, self._moving_upper,
                              self._static_lower.ravel(), self._static_upper.ravel()]).all()
            and np.all(boxes[~planes, 3:] >= 0.)
            and self.model.npair == 0
            and not np.any(self.model.geom_margin != 0.)
            and not np.any(self.model.geom_gap != 0.)
            and not (self.model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_OVERRIDE)
            and not np.any(np.isin(self.model.geom_type, [mujoco.mjtGeom.mjGEOM_HFIELD,
                                                         mujoco.mjtGeom.mjGEOM_SDF])))

    def _clear_poses(self, positions, rotations):
        """Prove sampled poses disjoint; uncertainty always keeps narrowphase."""
        if not self.broadphase or not self._boxes_supported:
            return np.zeros(len(positions), dtype=bool)
        local_center = .5*(self._moving_lower+self._moving_upper)
        local_radius = .5*(self._moving_upper-self._moving_lower)
        centers = positions + np.einsum('nij,j->ni', rotations, local_center)
        radii = np.einsum('nij,j->ni', np.abs(rotations), local_radius) + self._box_padding
        lower, upper = centers-radii, centers+radii
        # First discard static boxes outside the entire sampled trajectory.
        relevant = np.all((self._static_upper >= lower.min(axis=0)) &
                          (self._static_lower <= upper.max(axis=0)), axis=1)
        clear = np.ones(len(positions), dtype=bool)
        if np.any(relevant):
            overlap = np.all((upper[:, None] >= self._static_lower[relevant]) &
                             (lower[:, None] <= self._static_upper[relevant]), axis=2)
            clear &= ~np.any(overlap, axis=1)
        # A plane is unbounded. A pose is clear only on its positive side,
        # after subtracting the complete enclosing box's projected radius.
        for origin, normal in zip(self._plane_origins, self._plane_normals):
            clear &= (centers-origin)@normal - radii@np.abs(normal) > self._box_padding
        clear &= np.isfinite(np.r_[lower.ravel(), upper.ravel()]).all()
        return clear

    def check(self, reference, now, deadline, dt=.02, end_at=None):
        """Sample conservative hulls against every enabled static scene geometry."""
        end = (reference.end if reference.contact_preview is None else
               min(reference.end, reference.contact_preview['earliest_window_s']+.005))
        end = min(end, end_at) if end_at is not None else end
        times = np.linspace(now, end, max(2, int(np.ceil((end-now)/dt))+1))
        positions, _, accelerations, _ = reference.samples(times)
        forces = accelerations+[0., 0., 9.81]
        lengths = np.linalg.norm(forces,axis=1)
        regular = lengths > 1e-12
        z = forces/np.maximum(lengths[:,None],1e-12)
        x = np.array([1.,0.,0.])-z*z[:,0,None]
        x_lengths = np.linalg.norm(x,axis=1)
        regular &= x_lengths >= 1e-8
        x /= np.maximum(x_lengths[:,None],1e-12)
        y = np.cross(z,x)
        y /= np.maximum(np.linalg.norm(y,axis=1)[:,None],1e-12)
        x = np.cross(y,z)
        x /= np.maximum(np.linalg.norm(x,axis=1)[:,None],1e-12)
        rotations = np.stack((x,y,z),axis=-1)
        for index in np.flatnonzero(~regular):
            rotations[index] = oriented_frame(forces[index],[1.,0.,0.])
        quaternions = Rotation.from_matrix(rotations).as_quat(scalar_first=True)
        contact_time = (np.inf if reference.contact_preview is None else
                        reference.contact_preview['earliest_window_s'])
        clear = self._clear_poses(positions, rotations)
        for index, (timestamp, position, quaternion, disjoint) in enumerate(
                zip(times, positions, quaternions, clear)):
            if time.perf_counter() >= deadline:
                return False, 'SOLVER_DEADLINE'
            # The box proof already covers this exact original sampled pose.
            # Only the last pose must update externally inspectable query data.
            if disjoint and index != len(times)-1:
                continue
            self.data.qpos[self.qadr:self.qadr+3] = position
            self.data.qpos[self.qadr+3:self.qadr+7] = quaternion
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_collision(self.model, self.data)
            if self.data.ncon == 0:
                continue
            for contact in self.data.contact:
                geom_ids = list(contact.geom)
                if not any(self.model.geom_bodyid[geom_id] == self.body for geom_id in geom_ids):
                    continue
                names = [self.model.geom(geom_id).name for geom_id in geom_ids]
                aircraft = next(names[index] for index, geom_id in enumerate(geom_ids)
                                if self.model.geom_bodyid[geom_id] == self.body)
                surface = next((names[index] for index, geom_id in enumerate(geom_ids)
                                if self.model.geom_bodyid[geom_id] != self.body), '')
                allowed = (timestamp >= contact_time and aircraft in self.patch_names
                           and surface in self.plate_names)
                if contact.dist <= 0 and not allowed:
                    return False, 'PREDICTED_BODY_OR_EARLY_CONTACT'
        return True, None
