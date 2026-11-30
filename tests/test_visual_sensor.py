"""Real rendered pixels and native inference drive only admitted local bearings."""
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import pytest

from rm27_sim.autopilot.visual_heading import pixel_heading
from rm27_sim.autopilot.visual_sensor import CAMERA, VisualSensor, compose_scene


ROOT = Path(os.environ.get('RM27_INTEGRATION_ROOT', Path(__file__).resolve().parents[3]))
DETECTOR = ROOT/'components/rm27_tracking_rk3576/detector/build/video-replay/dart_rgb_stream'
CONFIG = ROOT/'configs/rk3576/nav_sim_green.conf'


def free_endpoint():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()


def plant():
    root=ET.fromstring('<mujoco><worldbody><body name="drone"><freejoint/>'
                      '<geom type="sphere" size=".01" mass=".142"/></body></worldbody></mujoco>')
    scene=compose_scene(root,root.find('worldbody/body'))
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    data=mujoco.MjData(model)
    # The physical yaw intentionally differs from the supplied estimated yaw.
    data.qpos[:3]=[0,0,1]
    yaw=math.radians(15)
    data.qpos[3:7]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
    mujoco.mj_forward(model,data)
    return SimpleNamespace(model=model,data=data),scene


def telemetry(stamp):
    return dict(quaternion=[1.,0.,0.,0.],attitude_time=stamp,
        source_timing={'ATTITUDE_QUATERNION':dict(valid=True,clock_domain='px4_boot',
            timestamp_field='time_boot_ms',timestamp_unit='ms',source_epoch=0,
            last_accepted_source_timestamp=round(stamp*1000),last_accepted_receipt_sim_time=stamp)})


@pytest.mark.skipif(not DETECTOR.is_file(),reason='Build the existing PC dart_rgb_stream target')
def test_rendered_sensor_pairs_capture_attitude_and_sends_missing_on_stale_or_blank(tmp_path):
    vehicle,scene=plant()
    marker=vehicle.model.geom(scene['landmark']['name']).id
    assert vehicle.model.geom_contype[marker]==vehicle.model.geom_conaffinity[marker]==0
    received=[]
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as receiver:
        receiver.bind(('127.0.0.1',0));receiver.settimeout(2.)
        with VisualSensor(vehicle,tmp_path/'sensor',DETECTOR,CONFIG,bind=free_endpoint(),
                peer=receiver.getsockname(),source_id='simulation-test',clock_epoch='test-boot') as sensor:
            for sequence in range(8):
                stamp=sequence*.1
                vehicle.data.time=stamp
                runtime=SimpleNamespace(telemetry=telemetry(stamp))
                if sequence==6:runtime.telemetry['attitude_time']=stamp-.2
                if sequence==7:vehicle.model.geom_rgba[marker,3]=0
                before=time.monotonic()
                sensor.step(runtime)
                capture= sensor.camera.last_metadata['host_render_started_monotonic_ns']/1e9
                assert before<=capture<=time.monotonic()
                # An asynchronous completion must use the owned capture snapshot.
                runtime.telemetry['quaternion'][:]=[0.,1.,0.,0.]
                runtime.telemetry['source_timing']['ATTITUDE_QUATERNION']['valid']=False
                deadline=time.monotonic()+2.
                while sensor.summary['sent']<=sequence and time.monotonic()<deadline:
                    sensor.step(runtime)
                    time.sleep(.002)
                wire,_=receiver.recvfrom(2048)
                row=json.loads(wire);received.append((wire,row))
                assert set(row)=={'schema_version','source_id','epoch','sequence','captured_monotonic_s',
                                  'bearing_rad','clock_domain','clock_epoch'}
                assert row['sequence']==sequence and row['captured_monotonic_s']==capture
                assert row['clock_domain']=='linux_monotonic' and row['clock_epoch']=='test-boot'
                assert row['source_id']=='simulation-test'
        summary=sensor.summary
    records=[json.loads(line) for line in (tmp_path/'sensor/detector/results.jsonl').read_text().splitlines()]
    valid=[row for _,row in received[:6] if row['bearing_rad'] is not None]
    assert valid
    for row in valid:
        item=records[row['sequence']]
        center=item['estimate']['pixel_measurement']['center']
        expected=pixel_heading([center['x'],center['y']],CAMERA,[1,0,0,0])
        assert row['bearing_rad']==pytest.approx(expected)
        assert row['bearing_rad']>.2  # Physical yaw would instead give roughly zero.
        assert item['capture_attitude']['quaternion_wxyz_frd_to_ned']==[1,0,0,0]
    assert received[6][1]['bearing_rad'] is None and received[7][1]['bearing_rad'] is None
    assert summary['rejection_reasons']['stale_capture_attitude']==1
    assert summary['passed'] and summary['sources_unchanged']
    assert summary['camera']['captured_frames']==8 and summary['camera']['recorded_frames']==0
    assert not (tmp_path/'sensor/camera/recording').exists()
    assert len(summary['source_sha256'])==4 and len(summary['inputs_sha256'])==2
    assert summary['datagrams_sha256']==hashlib.sha256(b''.join(wire for wire,_ in received)).hexdigest()
    assert not summary['observer']['worker_alive'] and summary['observer']['child_returncode'] is not None


def test_sensor_rejects_nonlocal_endpoint_before_opening_resources(tmp_path):
    with pytest.raises(ValueError,match='127.0.0.1'):
        VisualSensor(None,tmp_path/'sensor',DETECTOR,CONFIG,bind=('0.0.0.0',12345),
                     peer=('127.0.0.1',12346),source_id='test',clock_epoch='boot')
    assert not (tmp_path/'sensor').exists()
