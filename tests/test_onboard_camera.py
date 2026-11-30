"""Real passive onboard pixels use the installed generic recording contract."""
import hashlib
import json
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import cv2
import mujoco
import numpy as np
import pytest
from rm27_sim.replay.onboard_camera import CameraConfig, OnboardRecording, apply_marker_light
pytest.importorskip('rm27_tracking', reason='Install the validated rm27-tracking wheel')
from rm27_tracking.recording import RecordingSource, RecordingWriteError, RecordingWriter


@pytest.fixture
def plant():
    config=CameraConfig(width=128,height=96,fps=20,max_frames=8,max_payload_bytes=1024*1024)
    root=ET.fromstring('''<mujoco><visual><global offwidth="128" offheight="96"/>
      <headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>
      <map znear=".01"/></visual><worldbody>
      <body name="aircraft"><freejoint/><geom type="sphere" size=".01" mass=".15" group="5"/></body>
      <geom name="upper_red" type="box" pos="2 0 .4" size=".1 .3 .2" rgba="1 0 0 1"/>
      <geom name="lower_blue" type="box" pos="2 0 -.4" size=".1 .3 .2" rgba="0 0 1 1"/>
      </worldbody></mujoco>''')
    attributes=config.xml_attributes('aircraft')
    attributes.pop('body')
    ET.SubElement(root.find("worldbody/body[@name='aircraft']"),'camera',**attributes)
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    return SimpleNamespace(model=model,data=data)


def settings(**overrides):
    values=dict(width=128,height=96,fps=20,max_frames=8,max_payload_bytes=1024*1024)
    values.update(overrides)
    return values


def at(plant,time_s,*,lateral=0.):
    plant.data.time=time_s
    plant.data.qpos[1]=lateral
    mujoco.mj_forward(plant.model,plant.data)


def index(output):
    return [json.loads(line) for line in (output/'recording/frames.jsonl').read_text().splitlines()]


def test_actual_onboard_pixels_pose_phase_and_independent_replay_clock(plant,tmp_path,monkeypatch):
    rendered,buffers,poses=[],[],[]
    render=mujoco.Renderer.render
    def observe(renderer,*args,**kwargs):
        result=render(renderer,*args,**kwargs)
        rendered.append(kwargs['out'].copy())
        buffers.append(id(kwargs['out']))
        return result
    monkeypatch.setattr(mujoco.Renderer,'render',observe)
    output=tmp_path/'onboard'
    source=dict(sim_commit='fixture-source',scene_sha256='fixture-scene')
    phases=['INITIALIZE','TAKEOFF','HOVER','HOVER']
    with OnboardRecording(plant,output,settings(),source) as recording:
        for sequence,phase in enumerate(phases):
            at(plant,sequence/20,lateral=sequence*.15)
            camera=plant.model.camera('sitl_camera').id
            poses.append((plant.data.cam_xpos[camera].copy(),plant.data.cam_xmat[camera].reshape(3,3).copy()))
            assert recording.capture(phase)
            # Polling the same state cannot fabricate a second image.
            assert recording.capture(phase) is False
        result=recording.finish(True,'fixed_hover_completed')
        assert recording.writer.closed
    assert result['passed'] and result['complete'] and result['recorded_frames']==4
    assert len(rendered)==4 and len(set(buffers))==1
    assert not np.array_equal(rendered[0],rendered[-1])
    assert result['raw_rgb_sha256']==hashlib.sha256(b''.join(image.tobytes() for image in rendered)).hexdigest()
    rows=index(output)
    assert [row['sequence'] for row in rows]==list(range(4))
    assert [row['source_sequence'] for row in rows]==list(range(4))
    assert [row['timestamp_ns'] for row in rows]==[0,50_000_000,100_000_000,150_000_000]
    assert [row['flight_phase'] for row in rows]==phases
    for row,image,(position,rotation) in zip(rows,rendered,poses):
        assert row['source_kind']=='simulation' and row['clock_domain']=='mujoco_simulation'
        assert row['timestamp_semantic']=='simulation_state'
        assert row['driver_flags']==0 and row['driver_metadata_available'] is False
        assert row['source_version']==source
        assert row['format']==dict(fourcc='RGB3',width=128,height=96,stride=384,sizeimage=128*96*3)
        assert row['sha256']==hashlib.sha256(image.tobytes()).hexdigest()
        assert row['host_render_started_monotonic_ns']<=row['host_render_ended_monotonic_ns']==row['received_monotonic_ns']
        np.testing.assert_allclose(row['camera']['position_world_m'],position)
        actual=np.asarray(row['camera']['R_world_from_camera'])
        np.testing.assert_allclose(actual,rotation@np.diag([1.,-1.,-1.]))
        np.testing.assert_allclose(actual.T@actual,np.eye(3),atol=1e-7)
        assert np.linalg.det(actual)==pytest.approx(1.)
    for epoch in (123,9_000_000_000_000_000_000):
        monkeypatch.setattr('rm27_tracking.recording.monotonic_ns',lambda:epoch)
        frames=list(RecordingSource(output/'recording'))
        for row,image,frame in zip(rows,rendered,frames):
            np.testing.assert_array_equal(frame.image,image[:,:,::-1])
            assert frame.image.flags.owndata
            assert frame.acquisition_metadata==row
            assert frame.timestamp_ns==row['timestamp_ns']
            assert frame.received_monotonic_ns==frame.original_received_monotonic_ns==row['received_monotonic_ns']
            assert frame.replay_received_monotonic_ns==frame.host_received_monotonic_ns==epoch
    image=rendered[0].astype(np.int16)
    red=(image[:,:,0]>100)&(image[:,:,0]>image[:,:,2]+50)
    blue=(image[:,:,2]>100)&(image[:,:,2]>image[:,:,0]+50)
    assert red.sum()>20 and blue.sum()>20
    assert np.nonzero(red)[0].mean()<np.nonzero(blue)[0].mean()
    for name,sequence in (('first',0),('hover',2),('last',3)):
        np.testing.assert_array_equal(cv2.imread(str(output/f'{name}.png')),rendered[sequence][:,:,::-1])


def test_missed_schedule_slots_observe_actual_state_without_filling_images(plant,tmp_path):
    output=tmp_path/'missed'
    with OnboardRecording(plant,output,settings(),{}) as recording:
        at(plant,.004);assert recording.capture('INITIALIZE')
        at(plant,.01);assert recording.capture('INITIALIZE') is False
        at(plant,.16);assert recording.capture('HOVER')
        result=recording.finish(True,'completed')
    assert result['recorded_frames']==2 and result['skipped_schedule_slots']==2
    rows=index(output)
    assert [row['timestamp_ns'] for row in rows]==[4_000_000,160_000_000]
    assert [row['requested_simulation_timestamp_ns'] for row in rows]==[0,150_000_000]


def test_capture_without_raw_recording_retains_hash_previews_and_frame_bound(plant,tmp_path):
    output=tmp_path/'without-raw'
    frames=[]
    with OnboardRecording(plant,output,settings(max_frames=2,max_payload_bytes=1),{},record_raw=False) as camera:
        for stamp in (0.,.05):
            at(plant,stamp,lateral=stamp)
            assert camera.capture('VISUAL')
            frames.append(camera.rgb.copy())
        at(plant,.1)
        with pytest.raises(RuntimeError,match='frame limit'):
            camera.capture('VISUAL')
        result=camera.finish(True,'bounded_capture_complete')
    assert result['passed'] and result['captured_frames']==2 and result['recorded_frames']==0
    assert result['recording'] is None and result['writer'] is None and not result['record_raw']
    assert not (output/'recording').exists()
    assert result['raw_rgb_sha256']==hashlib.sha256(b''.join(frame.tobytes() for frame in frames)).hexdigest()
    assert (output/'first.png').is_file() and (output/'last.png').is_file()
    assert camera.last_metadata['host_render_started_monotonic_ns']<=camera.last_metadata['received_monotonic_ns']


def test_marker_light_targets_original_render_geom_and_preserves_default_and_physics(plant,tmp_path):
    target=plant.model.geom('upper_red').id
    fields=('geom_pos','geom_quat','geom_size','geom_rgba','geom_matid',
            'geom_contype','geom_conaffinity','body_mass','body_inertia','mat_emission')
    original={name:getattr(plant.model,name).copy() for name in fields}

    def rendered(scene):
        return [{name:(value.tolist() if isinstance(value,np.ndarray) else value)
                 for name in ('objid','objtype','type','dataid','matid','rgba','pos','mat','size',
                              'emission','specular','shininess','reflectance')
                 for value in (getattr(geom,name),)} for geom in scene.geoms[:scene.ngeom]]

    with OnboardRecording(plant,tmp_path/'default-light',settings(),{}) as camera:
        assert camera.capture('HOVER')
        default=rendered(camera.renderer.scene)
        assert apply_marker_light(plant.model,camera.renderer.scene) is None
        assert rendered(camera.renderer.scene)==default
        assert 'synthetic_marker_light' not in camera.last_metadata
        assert 'synthetic_marker_light' not in camera.finish(True,'completed')
    assert 'synthetic_marker_light' not in index(tmp_path/'default-light')[0]

    with OnboardRecording(plant,tmp_path/'lamp-on',settings(),{},
                          marker_light={'geom_name':'upper_red','emission':1.}) as camera:
        for stamp in (0.,.05):
            at(plant,stamp)
            state_before=np.empty(mujoco.mj_stateSize(plant.model,mujoco.mjtState.mjSTATE_INTEGRATION))
            mujoco.mj_getState(plant.model,plant.data,state_before,mujoco.mjtState.mjSTATE_INTEGRATION)
            assert camera.capture('HOVER')
            actual=rendered(camera.renderer.scene)
            expected=[dict(geom) for geom in default]
            for geom in expected:
                if geom['objtype']==mujoco.mjtObj.mjOBJ_GEOM and geom['objid']==target:
                    geom['emission']=1.
            assert actual==expected
            receipt=camera.last_metadata['synthetic_marker_light']
            assert receipt['geom_name']=='upper_red' and receipt['geom_id']==target
            assert receipt['original_emission']==0 and receipt['emission']==1
            assert 'not calibrated' in receipt['provenance']
            state_after=np.empty_like(state_before)
            mujoco.mj_getState(plant.model,plant.data,state_after,mujoco.mjtState.mjSTATE_INTEGRATION)
            np.testing.assert_array_equal(state_after,state_before)
            for name,value in original.items():
                np.testing.assert_array_equal(getattr(plant.model,name),value)
        assert camera.finish(True,'completed')['synthetic_marker_light']==receipt
    assert all(row['synthetic_marker_light']==receipt for row in index(tmp_path/'lamp-on'))


def test_frame_effect_records_exact_faulted_pixels_and_metadata_before_consumers(plant,tmp_path):
    output=tmp_path/'camera-blackout'
    rendered,expected=[],[]
    def blackout(rgb,metadata):
        # The effect sees real rendered pixels and their acquisition lineage.
        assert metadata['source_kind']=='simulation'
        assert metadata['timestamp_ns']==metadata['source_sequence']*50_000_000
        rendered.append(rgb.copy())
        if metadata['source_sequence']==1:
            rgb.fill(0)
            metadata['simulation_camera_effect']={'kind':'blackout','synthetic':True}
        expected.append(rgb.copy())
    with OnboardRecording(plant,output,settings(),{},frame_effect=blackout) as recording:
        for sequence,phase in enumerate(('INITIALIZE','HOVER','VISUAL')):
            at(plant,sequence/20,lateral=sequence*.1)
            assert recording.capture(phase)
            # This is the same owned buffer offered to the live detector.
            np.testing.assert_array_equal(recording.rgb,expected[-1])
            assert recording.last_metadata.get('simulation_camera_effect')==(
                {'kind':'blackout','synthetic':True} if sequence==1 else None)
        result=recording.finish(True,'completed')
    assert result['passed'] and len(rendered)==3
    assert np.count_nonzero(rendered[1])>0 and np.count_nonzero(expected[1])==0
    assert result['raw_rgb_sha256']==hashlib.sha256(b''.join(image.tobytes() for image in expected)).hexdigest()
    rows=index(output)
    assert [row['source_sequence'] for row in rows]==[0,1,2]
    assert [row['timestamp_ns'] for row in rows]==[0,50_000_000,100_000_000]
    assert rows[1]['simulation_camera_effect']=={'kind':'blackout','synthetic':True}
    assert 'simulation_camera_effect' not in rows[0] and 'simulation_camera_effect' not in rows[2]
    frames=list(RecordingSource(output/'recording'))
    for row,image,frame in zip(rows,expected,frames):
        assert row['sha256']==hashlib.sha256(image.tobytes()).hexdigest()
        assert frame.acquisition_metadata==row
        np.testing.assert_array_equal(frame.image,image[:,:,::-1])
    # Previews must describe the recorded effect, rather than the clean render.
    for name,sequence in (('first',0),('hover',1),('last',2)):
        np.testing.assert_array_equal(cv2.imread(str(output/f'{name}.png')),expected[sequence][:,:,::-1])


def test_frame_effect_exception_retains_prefix_and_closes_owned_resources(plant,tmp_path,monkeypatch):
    output=tmp_path/'camera-effect-failure'
    close=mujoco.Renderer.close
    closed=[]
    first=[]
    def effect(rgb,metadata):
        if metadata['source_sequence']==1:
            rgb.fill(0)
            metadata['simulation_camera_effect']={'kind':'interrupted_effect'}
            raise RuntimeError('injected camera effect failure')
        first.append(rgb.copy())
    def closing(renderer):
        closed.append(id(renderer))
        return close(renderer)
    monkeypatch.setattr(mujoco.Renderer,'close',closing)
    with pytest.raises(RuntimeError,match='injected camera effect failure'):
        with OnboardRecording(plant,output,settings(),{},frame_effect=effect) as recording:
            assert recording.capture('INITIALIZE')
            at(plant,.05,lateral=.1)
            recording.capture('HOVER')
    assert recording.writer.closed and id(recording.renderer) in closed
    assert recording.writer.payload.closed and recording.writer.index.closed
    manifest=json.loads((output/'recording/manifest.json').read_text())
    summary=json.loads((output/'summary.json').read_text())
    assert manifest['complete'] is summary['passed'] is summary['complete'] is False
    assert manifest['frame_count']==summary['recorded_frames']==1
    assert summary['raw_rgb_sha256']==hashlib.sha256(first[0].tobytes()).hexdigest()
    assert 'last' not in summary['previews'] and not (output/'last.png').exists()
    assert not (output/'hover.png').exists()
    with pytest.raises(ValueError,match='incomplete'):
        RecordingSource(output/'recording')
    frames=list(RecordingSource(output/'recording',allow_incomplete=True))
    assert len(frames)==1
    assert 'simulation_camera_effect' not in frames[0].acquisition_metadata
    np.testing.assert_array_equal(frames[0].image,first[0][:,:,::-1])


def test_clock_reset_is_rejected_before_scheduling_can_hide_it(plant,tmp_path):
    output=tmp_path/'reset'
    with pytest.raises(ValueError,match='clock moved backwards'):
        with OnboardRecording(plant,output,settings(),{}) as recording:
            at(plant,.05);recording.capture('HOVER')
            at(plant,.01);recording.capture('HOVER')
    manifest=json.loads((output/'recording/manifest.json').read_text())
    assert manifest['complete'] is False and manifest['frame_count']==1


def test_incomplete_writer_cannot_be_promoted_or_publish_unrecorded_last_pixels(plant,tmp_path):
    output=tmp_path/'already-incomplete'
    with OnboardRecording(plant,output,settings(),{}) as recording:
        assert recording.capture('INITIALIZE')
        original=recording.rgb.copy()
        # Real writer finalization is irreversible; the owner cannot promote
        # this verified prefix by subsequently asking the camera for success.
        recording.writer.finish(complete=False,reason='interrupted_storage')
        recording.rgb.fill(255)
        result=recording.finish(True,'completed')
    assert result['passed'] is result['complete'] is False
    assert result['reason']=='writer_did_not_complete'
    assert result['writer']['complete'] is False
    assert 'last' not in result['previews'] and not (output/'last.png').exists()
    assert not json.loads((output/'summary.json').read_text())['passed']
    with pytest.raises(ValueError,match='incomplete'):
        RecordingSource(output/'recording')
    frames=list(RecordingSource(output/'recording',allow_incomplete=True))
    assert len(frames)==1
    np.testing.assert_array_equal(frames[0].image,original[:,:,::-1])
    np.testing.assert_array_equal(cv2.imread(str(output/'first.png')),original[:,:,::-1])


@pytest.mark.parametrize('limit',['bytes','frames'])
def test_storage_limits_keep_only_complete_prefix(plant,tmp_path,limit):
    output=tmp_path/'limited'
    frame_bytes=128*96*3
    values=settings(**({'max_payload_bytes':2*frame_bytes+1} if limit=='bytes' else {'max_frames':2}))
    with pytest.raises(RuntimeError,match='limit reached'):
        with OnboardRecording(plant,output,values,{}) as recording:
            for sequence in range(3):
                at(plant,sequence/20)
                recording.capture('HOVER')
    manifest=json.loads((output/'recording/manifest.json').read_text())
    summary=json.loads((output/'summary.json').read_text())
    assert recording.writer.closed
    assert manifest['complete'] is summary['complete'] is summary['passed'] is False
    assert manifest['frame_count']==summary['recorded_frames']==2
    assert manifest['payload_bytes']==(output/'recording/payload.bin').stat().st_size==2*frame_bytes
    with pytest.raises(ValueError,match='incomplete'):
        RecordingSource(output/'recording')
    assert len(list(RecordingSource(output/'recording',allow_incomplete=True)))==2


@pytest.mark.parametrize('failure',['render','write'])
def test_capture_failure_closes_real_renderer_and_writer(plant,tmp_path,monkeypatch,failure):
    render,append,close=mujoco.Renderer.render,RecordingWriter.append,mujoco.Renderer.close
    calls={'render':0,'write':0};closed=[]
    def rendering(renderer,*args,**kwargs):
        calls['render']+=1
        if failure=='render' and calls['render']==2:
            raise RuntimeError('injected render failure')
        return render(renderer,*args,**kwargs)
    def writing(writer,payload,metadata):
        calls['write']+=1
        if failure=='write' and calls['write']==2:
            raise RecordingWriteError('injected write failure')
        return append(writer,payload,metadata)
    def closing(renderer):
        # Keep IDs only: retaining the renderer inside its monkeypatched close
        # closure creates a destructor cycle around the native EGL resources.
        closed.append(id(renderer))
        return close(renderer)
    monkeypatch.setattr(mujoco.Renderer,'render',rendering)
    monkeypatch.setattr(mujoco.Renderer,'close',closing)
    monkeypatch.setattr(RecordingWriter,'append',writing)
    output=tmp_path/'failure'
    with pytest.raises(RuntimeError,match=f'injected {failure} failure'):
        with OnboardRecording(plant,output,settings(),{}) as recording:
            recording.capture('INITIALIZE')
            at(plant,.05,lateral=.15)
            recording.capture('TAKEOFF')
    assert recording.writer.closed and id(recording.renderer) in closed
    assert recording.writer.payload.closed and recording.writer.index.closed
    manifest=json.loads((output/'recording/manifest.json').read_text())
    summary=json.loads((output/'summary.json').read_text())
    assert manifest['complete'] is summary['passed'] is False
    assert manifest['frame_count']==summary['recorded_frames']==1
    assert 'last' not in summary['previews'] and not (output/'last.png').exists()
    assert len(list(RecordingSource(output/'recording',allow_incomplete=True)))==1


def test_original_render_error_survives_cleanup_failure(plant,tmp_path,monkeypatch):
    render,finish,close=mujoco.Renderer.render,RecordingWriter.finish,mujoco.Renderer.close
    calls={'render':0,'finish':0};closed=[]
    def rendering(renderer,*args,**kwargs):
        calls['render']+=1
        if calls['render']==2:
            raise RuntimeError('original render failure')
        return render(renderer,*args,**kwargs)
    def finishing(writer,*args,**kwargs):
        calls['finish']+=1
        if calls['finish']==1:
            raise RecordingWriteError('secondary finalization failure')
        return finish(writer,*args,**kwargs)
    def closing(renderer):
        closed.append(id(renderer))
        return close(renderer)
    monkeypatch.setattr(mujoco.Renderer,'render',rendering)
    monkeypatch.setattr(mujoco.Renderer,'close',closing)
    monkeypatch.setattr(RecordingWriter,'finish',finishing)
    output=tmp_path/'secondary-failure'
    with pytest.raises(RuntimeError,match='original render failure') as raised:
        with OnboardRecording(plant,output,settings(),{}) as recording:
            recording.capture('INITIALIZE')
            at(plant,.05);recording.capture('HOVER')
    assert any('secondary finalization failure' in note for note in raised.value.__notes__)
    assert recording.writer.closed and id(recording.renderer) in closed
    assert recording.writer.payload.closed and recording.writer.index.closed
    assert not json.loads((output/'summary.json').read_text())['passed']
    assert len(list(RecordingSource(output/'recording',allow_incomplete=True)))==1


def test_body_camera_axes_projection_and_distance_from_actual_pixels(tmp_path):
    """Independent asymmetric world markers check orientation and perspective."""
    config=CameraConfig(width=320,height=240,fps=20,max_frames=4,max_payload_bytes=4*320*240*3)
    root=ET.fromstring('''<mujoco><visual><global offwidth="320" offheight="240"/>
      <headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>
      <map znear=".001"/></visual><worldbody>
      <body name="aircraft"><freejoint/><geom size=".01" mass=".15" group="5"/></body>
      </worldbody></mujoco>''')
    markers=[([2.,.4,0.],'1 0 0 1'),([2.,-.4,0.],'0 1 0 1'),
             ([2.,0.,.35],'0 0 1 1'),([2.,0.,-.35],'1 1 0 1')]
    for point,color in markers:
        ET.SubElement(root.find('worldbody'),'geom',type='sphere',pos=' '.join(map(str,point)),
                      size='.06',rgba=color)
    attributes=config.xml_attributes('aircraft');attributes.pop('body')
    ET.SubElement(root.find('worldbody/body'),'camera',**attributes)
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    data=mujoco.MjData(model)
    c,s=np.cos(.2),np.sin(.2)
    rz=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    rx=np.array([[1,0,0],[0,c,-s],[0,s,c]])
    poses=[([0,0,0],[1,0,0,0],np.eye(3)),
           ([0,0,0],[np.cos(.1),0,0,np.sin(.1)],rz),
           ([0,0,0],[np.cos(.1),np.sin(.1),0,0],rx),
           ([1,0,0],[1,0,0,0],np.eye(3))]
    images=[]
    with OnboardRecording(SimpleNamespace(model=model,data=data),tmp_path/'axes',
                          dict(width=320,height=240,fps=20,max_frames=4,max_payload_bytes=4*320*240*3),{}) as recording:
        for i,(position,quaternion,body_rotation) in enumerate(poses):
            data.qpos[:3]=position;data.qpos[3:7]=quaternion;data.time=i/20
            mujoco.mj_forward(model,data)
            assert recording.capture('CAMERA_CHECK')
            rgb=recording.rgb.copy();images.append(rgb)
            # Declared forward +body X, image right -body Y, down -body Z.
            optical=body_rotation@np.array([[0,0,1],[-1,0,0],[0,-1,0]])
            origin=np.asarray(position)+body_rotation@np.asarray(config.position_body_m)
            focal=240/(2*np.tan(np.deg2rad(70)/2))
            for channel,(point,_) in enumerate(markers):
                masks=[(rgb[:,:,0]>150)&(rgb[:,:,1]<50)&(rgb[:,:,2]<50),
                       (rgb[:,:,1]>150)&(rgb[:,:,0]<50)&(rgb[:,:,2]<50),
                       (rgb[:,:,2]>150)&(rgb[:,:,0]<50)&(rgb[:,:,1]<50),
                       (rgb[:,:,0]>150)&(rgb[:,:,1]>150)&(rgb[:,:,2]<50)]
                ys,xs=np.nonzero(masks[channel]);assert len(xs)>30
                camera_point=optical.T@(np.asarray(point)-origin)
                expected=np.array([159.5,119.5])+focal*camera_point[:2]/camera_point[2]
                np.testing.assert_allclose([xs.mean(),ys.mean()],expected,atol=1.3)
            np.testing.assert_allclose(recording.last_metadata['camera']['R_world_from_camera'],optical,atol=1e-12)
        recording.finish(True,'camera_check_complete')
    red=lambda image:(image[:,:,0]>150)&(image[:,:,1]<50)&(image[:,:,2]<50)
    assert red(images[-1]).sum()>3*red(images[0]).sum()
    for frame,rgb in zip(RecordingSource(tmp_path/'axes/recording'),images):
        np.testing.assert_array_equal(frame.image,rgb[:,:,::-1])
