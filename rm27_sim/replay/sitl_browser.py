"""Passive mjviser playback of recorded SITL poses and original camera pixels."""
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
from time import monotonic, sleep

import mujoco
import numpy as np

from ..autopilot.bridge.frames import attitude_to_ap, to_ap


def _json_rows(path, limit):
    """Bound each line and the retained timeline; never retain raw RGB here."""
    with Path(path).open() as stream:
        for number, line in enumerate(iter(lambda: stream.readline(1024 * 1024 + 1), '')):
            if len(line) > 1024 * 1024 or number >= limit:
                raise ValueError(f'{Path(path).name} exceeds viewer metadata bounds')
            yield json.loads(line)


def _vector(value, size):
    value = np.asarray(value, float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError('invalid recorded numeric vector')
    return value


def _nanoseconds(seconds):
    if not np.isfinite(seconds):
        raise ValueError('invalid recorded time')
    return round(seconds * 1e9)


def _telemetry(row):
    """Retain only bounded fields consumed by the dashboard."""
    result = {}
    for key, size in (('quaternion', 4), ('local_position', 3), ('local_velocity', 3)):
        if key in row:
            result[key] = _vector(row[key], size).tolist()
    for key in ('attitude_time', 'local_time', 'heartbeat_time'):
        if key in row:
            _nanoseconds(row[key])
            result[key] = row[key]
    if 'mode' in row:
        if not isinstance(row['mode'], str) or len(row['mode']) > 64:
            raise ValueError('invalid telemetry mode')
        result['mode'] = row['mode']
    if 'armed' in row:
        if type(row['armed']) is not bool:
            raise ValueError('invalid telemetry armed state')
        result['armed'] = row['armed']
    result['source_timing'] = {
        name: {key: timing.get(key, False) for key in ('valid', 'restart_required')}
        for name, timing in row.get('source_timing', {}).items()
        if name in ('ATTITUDE_QUATERNION', 'LOCAL_POSITION_NED')}
    return result


def _sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class RecordedFlight:
    """One private model, bounded pose/index metadata, and one decoded image.

    Only the logged aircraft pose is reconstructed. Other scene objects retain
    their initialization state; this is not a full dynamics-state replay.
    """

    def __init__(self, root, scene_path=None):
        from rm27_tracking.recording import RecordingSource

        self.root = Path(root).resolve()
        self.summary = json.loads((self.root / 'summary.json').read_text())
        flight = self.root / 'flight'
        self.flight_summary = json.loads((flight / 'summary.json').read_text())
        recorded_version = self.flight_summary['versions']['mujoco']
        if recorded_version != mujoco.__version__:
            raise ValueError(f'recording requires MuJoCo {recorded_version}; running {mujoco.__version__}')
        self.scene_path = Path(scene_path or self.flight_summary['scene']).resolve()
        if _sha256(self.scene_path) != self.flight_summary['scene_sha256']:
            raise ValueError('recorded scene SHA-256 mismatch')
        self.model = mujoco.MjModel.from_binary_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.origin = self.data.site_xpos[self.model.site('slot_1').id].copy()
        joint = self.model.joint('drone_1_free').id
        self.qadr = int(self.model.jnt_qposadr[joint])
        self.rows = []
        for row in _json_rows(flight / 'frames.jsonl', 100_000):
            state = row['physical_state']
            t = row['simulation_s']
            p, q = _vector(state['position'], 3), _vector(state['quaternion'], 4)
            if (not np.isfinite(t) or not np.isclose(np.linalg.norm(q), 1, atol=1e-5)
                    or (self.rows and t <= self.rows[-1]['simulation_s'])):
                raise ValueError('invalid or unordered recorded pose')
            # Keep firmware telemetry separate from the pose used by 3D replay.
            self.rows.append({'simulation_s': t, 'phase': row['phase'],
                              'physical_state': {'position': p, 'quaternion': q},
                              'telemetry': _telemetry(row.get('telemetry', {})),
                              'controls': (_vector(row['controls'], 4).tolist()
                                           if row.get('controls') is not None else None)})
        if not self.rows:
            raise ValueError('recorded pose log is empty')
        self.times = np.array([r['simulation_s'] for r in self.rows])
        self.times_ns = [_nanoseconds(t) for t in self.times]
        self.positions = self.origin + np.array([to_ap(r['physical_state']['position']) for r in self.rows])
        self.images = []
        # The shared reader owns schema, ordering, bounds and full-payload
        # validation. Images are discarded immediately, retaining only indices.
        source = RecordingSource(flight / 'camera' / 'recording')
        try:
            for frame in source:
                if len(self.images) >= 20_000:
                    raise ValueError('camera index exceeds viewer metadata bounds')
                metadata = frame.acquisition_metadata
                if (frame.clock_domain != 'mujoco_simulation'
                        or metadata.get('source_kind') != 'simulation'
                        or metadata.get('timestamp_semantic') != 'simulation_state'
                        or metadata.get('source_version', {}).get('scene_sha256') != self.flight_summary['scene_sha256']):
                    raise ValueError('camera clock or scene provenance does not match this flight')
                if self.images and frame.timestamp_ns <= self.images[-1]['timestamp_ns']:
                    raise ValueError('camera simulation times must increase within one recorded flight')
                self.images.append(metadata)
        finally:
            source.close()
        if not self.images:
            raise ValueError('camera recording is empty')
        self.image_times = [r['timestamp_ns'] / 1e9 for r in self.images]
        self.detections = self._detections()
        self.commands = self._commands()
        self.command_times = [(r['timestamp_ns'], r['host_monotonic_ns']) for r in self.commands]
        self.payload = (flight / 'camera' / 'recording' / 'payload.bin').open('rb')

    def _detections(self):
        path = self.root / 'vision/results.jsonl'
        detections = {}
        if not path.exists():
            return detections
        sources = {(r['stream_id'], r['source_sequence']): r for r in self.images}
        previous = -1
        for result in _json_rows(path, 20_000):
            key = (result['stream_epoch'], result['source_sequence'])
            source = sources.get(key)
            if (source is None or key in detections or source['timestamp_ns'] <= previous
                    or result['rgb_sha256'] != source['sha256']
                    or result['simulation_timestamp_us'] != source['timestamp_ns'] // 1000
                    or result['metadata'].get('source_version') != source['source_version']):
                raise ValueError('detector frame identity, order or RGB hash mismatch')
            previous = source['timestamp_ns']
            estimate = result['estimate']
            measurement = estimate.get('pixel_measurement', {})
            detection = {'status': str(estimate.get('state', 'UNAVAILABLE')), 'confirmed': False}
            if (measurement.get('valid') and measurement.get('new_measurement')
                    and measurement.get('tracker_confirmed') and measurement.get('selected_count') == 1):
                width, height = source['format']['width'], source['format']['height']
                if (measurement.get('coordinate_frame') != 'source_image_pixel_centers'
                        or measurement.get('source_sequence') != key[1]
                        or measurement.get('timestamp_us') != source['timestamp_ns'] // 1000
                        or (measurement.get('source_width'), measurement.get('source_height')) != (width, height)):
                    raise ValueError('detector pixel provenance mismatch')
                center = _vector([measurement['center']['x'], measurement['center']['y']], 2)
                box = _vector(measurement['bbox_xywh'], 4)
                x, y, w, h = box
                if (not measurement['center'].get('valid') or not 0 <= center[0] < width
                        or not 0 <= center[1] < height or x < 0 or y < 0 or w <= 0 or h <= 0
                        or x + w > width or y + h > height):
                    raise ValueError('detector pixels outside source image')
                detection.update(confirmed=True, status='CONFIRMED', center=center.tolist(), bbox=box.tolist())
            detections[key] = detection
        return detections

    def _commands(self):
        """Only pair actual local-send completion events; never infer commands."""
        path = self.root / 'observations.jsonl'
        commands, pending = [], None
        if not path.exists():
            path = self.root / 'flight/setpoints.jsonl'
        if not path.exists():
            return commands
        for event in _json_rows(path, 200_000):
            if event.get('event') == 'setpoint':
                if pending is not None:
                    raise ValueError('setpoint missing send completion before next command')
                pending = dict(timestamp_ns=_nanoseconds(event['simulation_s']),
                               position_ned_m=_vector(event['position_ned_m'], 3).tolist(),
                               yaw_rad=float(event['yaw_rad']),
                               command_origin=event.get('command_origin', 'visual_observation'),
                               source_identity=event.get('source_identity'),
                               observation_fresh=bool(event['observation_fresh']),
                               host_pre_send_monotonic_ns=int(event['host_pre_send_monotonic_ns']))
                if not np.isfinite(pending['yaw_rad']):
                    raise ValueError('invalid setpoint yaw')
                if pending['command_origin'] not in ('visual_observation', 'fixed_waypoint'):
                    raise ValueError('invalid setpoint origin')
                if pending['command_origin'] == 'fixed_waypoint' and (
                        pending['source_identity'] is not None or pending['observation_fresh']):
                    raise ValueError('fixed waypoint command cannot claim an image observation')
                identity = pending['source_identity']
                if identity is not None and (not isinstance(identity, list) or len(identity) != 2
                        or any(type(value) is not int or value < 0 for value in identity)):
                    raise ValueError('invalid setpoint source identity')
            elif event.get('event') == 'setpoint_send_completed':
                if (pending is None or _nanoseconds(event['simulation_s']) != pending['timestamp_ns']
                        or event.get('source_identity') != pending['source_identity']
                        or event['host_monotonic_ns'] < pending['host_pre_send_monotonic_ns']
                        or (commands and pending['timestamp_ns'] <= commands[-1]['timestamp_ns'])):
                    raise ValueError('unmatched or unordered setpoint send completion')
                pending['host_monotonic_ns'] = int(event['host_monotonic_ns'])
                commands.append(pending)
                pending = None
        # A final uncompleted write is not a sent command. Its omission is
        # intentional, including when a recording ended during a send.
        return commands

    def snapshot(self, image_index):
        """Retrospective detection for this image; state/commands at exposure time.

        Simulation timestamps are compared as integer ns. At an equal simulation
        time, host send completion must precede the original render completion.
        Replay's current host clock is never compared to the recording clock.
        """
        camera = self.images[image_index]
        timestamp = camera['timestamp_ns']
        index = bisect_right(self.times_ns, timestamp) - 1
        row = self.rows[index] if index >= 0 else None
        telemetry = row.get('telemetry', {}) if row else {}
        t = timestamp / 1e9
        state = {'attitude': None, 'position': None, 'velocity': None, 'mode': None,
                 'armed': None, 'motors': None, 'ages_ms': {}}
        for name, clock, fields, message in (
                ('attitude', 'attitude_time', ('quaternion',), 'ATTITUDE_QUATERNION'),
                ('position', 'local_time', ('local_position', 'local_velocity'), 'LOCAL_POSITION_NED'),
                ('heartbeat', 'heartbeat_time', ('mode', 'armed'), None)):
            received = telemetry.get(clock)
            timing = telemetry.get('source_timing', {}).get(message, {})
            if received is None or any(field not in telemetry for field in fields):
                continue
            age = (timestamp - _nanoseconds(received)) / 1e9
            state['ages_ms'][name] = age * 1000
            # Match the existing navigation freshness contract, without using it
            # to drive or authorize any flight action from this viewer.
            if age < 0 or age > (1. if name == 'heartbeat' else .3):
                continue
            if message and (not timing.get('valid') or timing.get('restart_required')):
                continue
            if name == 'attitude':
                q = _vector(telemetry['quaternion'], 4)
                if not np.isclose(np.linalg.norm(q), 1, atol=1e-3):
                    raise ValueError('invalid telemetry quaternion')
                w, x, y, z = q / np.linalg.norm(q)
                state['attitude'] = np.rad2deg([
                    np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
                    np.arcsin(np.clip(2*(w*y-z*x), -1, 1)),
                    np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))]).tolist()
            elif name == 'position':
                state['position'] = _vector(telemetry['local_position'], 3).tolist()
                state['velocity'] = _vector(telemetry['local_velocity'], 3).tolist()
            else:
                state.update(mode=str(telemetry['mode']), armed=bool(telemetry['armed']))
        if row and timestamp - self.times_ns[index] <= 300_000_000 and row['controls'] is not None:
            state['motors'] = _vector(row['controls'], 4).tolist()
        command_index = bisect_right(self.command_times, (timestamp, camera['received_monotonic_ns'])) - 1
        command = dict(self.commands[command_index]) if command_index >= 0 else None
        if command:
            command['age_ms'] = (timestamp - command['timestamp_ns']) / 1e6
        return dict(time_s=t, image_index=image_index, source_sequence=camera['source_sequence'],
                    stream_id=camera['stream_id'], phase=camera.get('flight_phase', row['phase'] if row else 'UNKNOWN'),
                    detection=self.detections.get((camera['stream_id'], camera['source_sequence'])),
                    state=state, command=command)

    def apply(self, index):
        row = self.rows[index]
        state = row['physical_state']
        self.data.qpos[self.qadr:self.qadr + 3] = self.origin + to_ap(state['position'])
        self.data.qpos[self.qadr + 3:self.qadr + 7] = attitude_to_ap(state['quaternion'])
        self.data.time = row['simulation_s']
        mujoco.mj_forward(self.model, self.data)
        return row

    def camera_index(self, time_s):
        return max(0, min(len(self.images) - 1, bisect_right(self.image_times, time_s) - 1))

    def image(self, index):
        from rm27_tracking.camera import decode_buffer

        row = self.images[index]
        self.payload.seek(row['payload_offset'])
        payload = self.payload.read(row['bytesused'])
        if len(payload) != row['bytesused'] or hashlib.sha256(payload).hexdigest() != row['sha256']:
            raise ValueError('camera payload changed or hash mismatch')
        fmt = row['format']
        active = memoryview(payload)[row.get('plane_metadata', {}).get('data_offset', 0):]
        try:
            bgr = decode_buffer(active, fmt['width'], fmt['height'], fmt['fourcc'], fmt['stride'])
        finally:
            active.release()
        return np.ascontiguousarray(bgr[:, :, ::-1])

    def close(self):
        self.payload.close()


def view_sitl(root, *, scene_path=None, host='127.0.0.1', port=8081):
    """Serve recorded state only, without a PX4 runtime or physics stepping."""
    try:
        import viser
        from mjviser import ViserMujocoScene
        from importlib.metadata import version
        if version('mjviser') != '0.0.14' or version('viser') != '1.1.1':
            raise RuntimeError('use the tested mjviser==0.0.14 / viser==1.1.1 for this viewer')
    except ImportError as exc:
        raise RuntimeError('Install requirements-sitl-viewer.txt in an isolated environment '
                           'with the recording\'s MuJoCo version and rm27-tracking wheel') from exc

    from .sitl_dashboard import camera_html, telemetry_html

    replay = RecordedFlight(root, scene_path)
    server = None
    try:
        model, data = replay.model, replay.data
        support = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'visual_setup_temporary_support')
        support_pose = None
        if support >= 0:
            support_quat = np.empty(4)
            mujoco.mju_mat2Quat(support_quat, data.geom_xmat[support])
            support_pose = (data.geom_xpos[support].copy(), model.geom_size[support].copy(), support_quat)
        # Display-only changes to this private in-memory model. The recorded
        # scene and raw camera files are never modified.
        for i in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ''
            if '_collision_' in name or i == support or (
                    name == 'simulation_fixture_green_beacon' and replay.summary.get('source_kind') == 'native_field'):
                model.geom_rgba[i, 3] = 0
            elif name.startswith('drone_'):
                model.geom_group[i] = 0
        model.site_rgba[:, 3] = 0
        server = viser.ViserServer(host=host, port=port, label='Recorded PX4 flight · mjviser', verbose=False)
        scene = ViserMujocoScene(server, model, num_envs=1)
        scene.camera_tracking_enabled = False
        scene.site_groups_visible[:] = [False] * 6
        scene.request_update()
        server.scene.set_up_direction('+z')
        server.scene.set_global_visibility(True)
        server.gui.configure_theme(dark_mode=True, show_logo=False, show_share_button=False)
        server.gui.main_panel.dock_right()
        server.gui.main_panel.set_width(300)
        server.scene.add_line_segments('/recorded-path',
                                      points=np.stack((replay.positions[:-1], replay.positions[1:]), axis=1),
                                      colors=(40, 180, 240), thickness=1, thickness_units='screen')
        support_handle = None
        if support_pose:
            support_handle = server.scene.add_box('/setup-support', dimensions=tuple(2 * support_pose[1]),
                                                  position=support_pose[0], wxyz=support_pose[2], color=(240, 165, 38))
        removed_at = next((e['simulation_s'] for e in replay.flight_summary.get('events', [])
                           if e['event'] == 'setup_support_removed'), float('inf'))

        @server.on_client_connect
        def _connected(client):
            client.camera.position = (14, -13, 9)
            client.camera.look_at = (4.5, 0, 2)
            client.camera.up_direction = (0, 0, 1)
            client.camera.fov = np.deg2rad(45)

        server.gui.add_markdown('**3D 場景＋機載 FPV · 錄製回放**  \n'
                                '左上角為原始相機影像；Play 只播放記錄。')
        play = server.gui.add_checkbox('Play', initial_value=False)
        loop = server.gui.add_checkbox('Loop', initial_value=True)
        speed = server.gui.add_dropdown('Speed', options=('0.25×', '0.5×', '1×', '2×', '4×'), initial_value='1×')
        seek = server.gui.add_slider('Simulation time (s)', min=float(replay.times[0]),
                                     max=float(replay.times[-1]), step=.02, initial_value=float(replay.times[0]))
        annotations = server.gui.add_checkbox('標記與已送出指令', initial_value=True)
        show_instruments = server.gui.add_checkbox('顯示獨立儀表面板', initial_value=False)
        visual_times = [r['timestamp_ns']/1e9 for r in replay.images if r.get('flight_phase') == 'VISUAL']
        if visual_times:
            jump = server.gui.add_button('跳至視覺段')
            @jump.on_click
            def _jump(_):
                seek.value = visual_times[0]
        status = server.gui.add_markdown('Loading recorded frame…')
        camera_panel = server.gui.add_panel()
        with camera_panel.add_tab('機載相機'):
            fpv = server.gui.add_html('')
        camera_panel.float(x=12, y=12, width=440, height=500)
        instrument_panel = server.gui.add_panel(visible=False)
        with instrument_panel.add_tab('PX4 遙測 · 錄製回放'):
            instruments = server.gui.add_html('')
        instrument_panel.float(x=-12, y=12, width=350, height=620)

        @show_instruments.on_update
        def _instruments(_):
            instrument_panel.visible = show_instruments.value
        print(json.dumps({'status': 'READY', 'url': f'http://{host}:{server.get_port()}',
                          'poses': len(replay.rows), 'camera_frames': len(replay.images),
                          'mujoco': mujoco.__version__, 'mjviser': version('mjviser'),
                          'viser': version('viser'), 'scene_sha256': replay.flight_summary['scene_sha256']},
                         ensure_ascii=False), flush=True)
        last_wall, last_pose, last_display = monotonic(), -1, None
        while True:
            now = monotonic()
            elapsed, last_wall = now - last_wall, now
            if play.value:
                t = seek.value + elapsed * float(speed.value[:-1])
                if t > replay.times[-1]:
                    t = replay.times[0] if loop.value else replay.times[-1]
                    if not loop.value:
                        play.value = False
                seek.value = float(t)
            display_time = float(seek.value)
            index = max(0, bisect_right(replay.times, display_time) - 1)
            if index != last_pose:
                row = replay.apply(index)
                scene.update_from_mjdata(data)
                if support_handle:
                    support_handle.visible = row['simulation_s'] < removed_at
                last_pose = index
            image_index = replay.camera_index(display_time)
            display = (image_index, annotations.value)
            if display != last_display:
                snapshot = replay.snapshot(image_index)
                with server.atomic():
                    fpv.content = camera_html(replay.image(image_index), snapshot, annotations.value)
                    instruments.content = telemetry_html(snapshot)
                    status.content = (f"**{snapshot['phase']}** · 相機 {snapshot['time_s']:.3f} s · "
                                      f"影格 {image_index+1}/{len(replay.images)}")
                last_display = display
            sleep(1 / 30)
    finally:
        try:
            if server is not None:
                server.stop()
        finally:
            replay.close()
