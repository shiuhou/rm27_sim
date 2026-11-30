"""Bounded real RGB transport, native detector and child lifecycle behavior."""
import json
import hashlib
import os
from pathlib import Path
import sys
import time
import tracemalloc

import cv2
import numpy as np
import pytest

from rm27_sim.replay.vision_observer import RGBObserver


INTEGRATION_ROOT = Path(os.environ.get('RM27_INTEGRATION_ROOT', Path(__file__).resolve().parents[3]))
DETECTOR_ROOT = INTEGRATION_ROOT/'components/rm27_tracking_rk3576/detector'
NATIVE = DETECTOR_ROOT/'build/video-replay/dart_rgb_stream'
CONFIG = DETECTOR_ROOT/'tools/video_replay/simulation_green.conf'


def metadata(sequence=0, epoch=0, width=640, height=480):
    return dict(source_sequence=sequence, stream_id=epoch, timestamp_ns=sequence*100_000_000,
                source_kind='simulation', clock_domain='mujoco_simulation',
                format=dict(fourcc='RGB3', width=width, height=height, stride=width*3))


def wait_result(observer):
    deadline = time.monotonic()+4.
    while time.monotonic() < deadline:
        result = observer.poll()
        if result is not None:return result
        time.sleep(.002)
    pytest.fail('vision result did not arrive within test deadline')


def wait_completed(observer, count):
    deadline = time.monotonic()+4.
    while time.monotonic() < deadline:
        observer.poll() if observer.stats['requests_failed'] else None
        if observer.stats['completed'] >= count:return
        time.sleep(.002)
    pytest.fail('vision worker did not complete within test deadline')


def child(tmp_path, action):
    executable = tmp_path/'child.py'
    executable.write_text(f'#!{sys.executable}\n'+'''import json, sys, time
while True:
    line=sys.stdin.buffer.readline()
    if not line:break
    header=json.loads(line)
    count=header['stride']*header['height']
    payload=sys.stdin.buffer.read(count)
    if len(payload)!=count:raise RuntimeError('truncated test request')
'''+''.join('    '+line+'\n' for line in action.splitlines()))
    executable.chmod(0o755)
    config = tmp_path/'config.json';config.write_text('{}')
    return executable, config


@pytest.mark.skipif(not NATIVE.is_file(), reason='Build the RK3576 Tracking dart_rgb_stream host target')
def test_real_native_detector_copies_capture_and_keeps_source_clock_and_restart(tmp_path):
    observer = RGBObserver(NATIVE, CONFIG, tmp_path/'native', timeout_s=2.)
    with observer:
        rows = []
        for sequence in range(6):
            rgb = np.full((480, 640, 3), 20, np.uint8)
            cv2.circle(rgb, (375,190), 6, (10,235,10), -1)
            cv2.circle(rgb, (375,190), 1, (245,245,245), -1)
            meta = metadata(sequence)
            telemetry = dict(quaternion=[1.,0.,0.,0.], attitude_time=sequence*.1,
                source_timing={'ATTITUDE_QUATERNION': dict(timestamp_field='time_boot_ms',
                    timestamp_unit='ms', clock_domain='px4_boot', source_epoch=0,
                    last_accepted_source_timestamp=sequence*100,
                    last_accepted_receipt_sim_time=sequence*.1, valid=True,
                    duplicate_count=999)}, rates=[.1,.2,.3])
            observer.submit(rgb, meta, telemetry)
            rgb.fill(0);meta['source_sequence']=999;telemetry['quaternion'][0]=0.
            telemetry['source_timing']['ATTITUDE_QUATERNION']['valid']=False
            row = wait_result(observer);rows.append(row)
            assert row['metadata']['source_sequence']==sequence
            assert row['telemetry']['quaternion']==[1.,0.,0.,0.]
            assert row['host_processing_completed_monotonic_ns']>=row['host_processing_started_monotonic_ns']
            assert row['estimate']['rgb_stream']['simulation_timestamp_us']==sequence*100_000
            assert not row['estimate']['safe_for_control']
        measurement = rows[-1]['estimate']['pixel_measurement']
        assert measurement['valid'] and measurement['tracker_confirmed']
        assert measurement['center']['x']==pytest.approx(375,abs=1)
        assert measurement['center']['y']==pytest.approx(190,abs=1)
        assert not rows[0]['estimate']['pixel_measurement']['valid']
        observer.submit(np.full((480,640,3),20,np.uint8), metadata(0,epoch=1), {})
        restart = wait_result(observer)
        assert restart['estimate']['rgb_stream']['stream_epoch']==1
        assert not restart['estimate']['pixel_measurement']['valid']
    assert not observer.stats['worker_alive']
    assert observer.stats['child_returncode'] is not None
    assert observer.stats['completed']==7
    stored=[json.loads(line) for line in (tmp_path/'native/results.jsonl').read_text().splitlines()]
    assert len(stored)==observer.stats['completed_records']==7
    assert [row['source_sequence'] for row in stored]==[0,1,2,3,4,5,0]
    assert [row['stream_epoch'] for row in stored]==[0,0,0,0,0,0,1]
    assert stored[5]['estimate']==rows[5]['estimate']
    assert stored[5]['metadata']==rows[5]['metadata']
    assert stored[5]['capture_attitude']==dict(quaternion_wxyz_frd_to_ned=[1.,0.,0.,0.],
        receipt_simulation_s=.5, source_timing=dict(timestamp_field='time_boot_ms',
            timestamp_unit='ms', clock_domain='px4_boot', source_epoch=0,
            last_accepted_source_timestamp=500, last_accepted_receipt_sim_time=.5, valid=True))
    assert stored[6]['capture_attitude']=={}
    assert 'telemetry' not in stored[5] and 'rates' not in stored[5]['capture_attitude']
    assert observer.stats['results_closed']


def test_slow_child_has_one_pending_frame_and_result_with_bounded_owned_memory(tmp_path):
    executable, config = child(tmp_path, "time.sleep(.1)\nprint(json.dumps(dict(rgb_stream=header, pixel_measurement={}, first_pixel=payload[0])), flush=True)")
    rgb = np.full((96,128,3),7,np.uint8)
    with RGBObserver(executable,config,tmp_path/'bounded',timeout_s=1.) as observer:
        observer.submit(rgb,metadata(0,width=128,height=96),{})
        deadline=time.monotonic()+2.
        while observer.stats['pending_frames'] and time.monotonic()<deadline:time.sleep(.002)
        assert not observer.stats['pending_frames']
        tracemalloc.start()
        try:
            for sequence in range(1,101):
                observer.submit(rgb,metadata(sequence,width=128,height=96),{})
            _, peak=tracemalloc.get_traced_memory()
        finally:tracemalloc.stop()
        rgb.fill(99)
        wait_completed(observer,2)
        result=observer.poll()
        assert result['metadata']['source_sequence']==100 and result['estimate']['first_pixel']==7
        stats=observer.stats
        assert stats['max_pending_frames']==stats['max_pending_results']==1
        assert stats['replaced_frames']>=98 and stats['replaced_results']>=1
        assert peak < 10*rgb.nbytes+512*1024
    stored=[json.loads(line) for line in (tmp_path/'bounded/results.jsonl').read_text().splitlines()]
    assert [row['source_sequence'] for row in stored]==[0,100]
    expected=hashlib.sha256(np.full((96,128,3),7,np.uint8).tobytes()).hexdigest()
    assert all(row['rgb_sha256']==expected for row in stored)
    assert len(stored)==observer.stats['completed']==observer.stats['completed_records']
    assert observer.stats['results_closed']


def test_completed_record_limit_retains_prefix_and_closes_owned_file(tmp_path):
    executable,config=child(tmp_path,"print(json.dumps(dict(rgb_stream=header,pixel_measurement={})),flush=True)")
    observer=RGBObserver(executable,config,tmp_path/'record-limit',max_completed_records=1)
    with pytest.raises(RuntimeError,match='completed-record limit'):
        with observer:
            frame=np.zeros((2,2,3),np.uint8)
            observer.submit(frame,metadata(width=2,height=2),{})
            wait_result(observer)
            observer.submit(frame,metadata(1,width=2,height=2),{})
            wait_result(observer)
    rows=[json.loads(line) for line in (tmp_path/'record-limit/results.jsonl').read_text().splitlines()]
    assert len(rows)==observer.stats['completed_records']==1 and rows[0]['source_sequence']==0
    assert observer.stats['results_closed'] and not observer.stats['worker_alive']
    assert observer.stats['child_returncode'] is not None
    with pytest.raises(ValueError,match='max_completed_records'):
        RGBObserver(executable,config,tmp_path/'bad-limit',max_completed_records=0)


def test_replay_can_compare_results_without_writing_duplicate_records(tmp_path):
    executable,config=child(tmp_path,"print(json.dumps(dict(rgb_stream=header,pixel_measurement={})),flush=True)")
    with RGBObserver(executable,config,tmp_path/'no-duplicate',record_results=False,max_completed_records=1) as observer:
        observer.submit(np.zeros((2,2,3),np.uint8),metadata(width=2,height=2),{})
        assert wait_result(observer)['metadata']['source_sequence']==0
    assert observer.stats['completed']==1 and observer.stats['completed_records']==0
    assert observer.stats['results_closed'] and not observer.stats['results_recording_enabled']
    assert not (tmp_path/'no-duplicate/results.jsonl').exists()


@pytest.mark.parametrize('blocked_stage', ('write','read'))
def test_blocked_child_request_deadline_is_reported_and_process_is_reaped(tmp_path,blocked_stage):
    executable,config=child(tmp_path,"time.sleep(30)")
    if blocked_stage=='write':
        executable.write_text(executable.read_text().replace('while True:', 'time.sleep(30)\nwhile True:',1))
    observer=RGBObserver(executable,config,tmp_path/'timeout',timeout_s=.1)
    with pytest.raises(RuntimeError,match='host deadline'):
        with observer:
            observer.submit(np.zeros((480,640,3),np.uint8),metadata(),{})
            wait_result(observer)
    assert observer.stats['requests_failed']==1
    assert not observer.stats['worker_alive'] and observer.stats['child_returncode'] is not None


def test_invalid_echo_and_stderr_are_bounded_and_propagated(tmp_path):
    executable,config=child(tmp_path,"sys.stderr.write('x'*100000+'END\\n');sys.stderr.flush()\nheader['source_sequence']+=1\nprint(json.dumps(dict(rgb_stream=header,pixel_measurement={})),flush=True)")
    observer=RGBObserver(executable,config,tmp_path/'bad-echo',timeout_s=1.)
    with pytest.raises(RuntimeError,match='source identity'):
        with observer:
            observer.submit(np.zeros((2,2,3),np.uint8),metadata(width=2,height=2),{})
            wait_result(observer)
    retained=(tmp_path/'bad-echo/stderr.log').read_bytes()
    assert len(retained)<=observer.max_stderr_bytes and retained.endswith(b'END\n')
    assert observer.stats['stderr_truncated'] and observer.stats['stderr_bytes']==100004
    assert observer.stats['child_returncode'] is not None and not observer.stats['worker_alive']


def test_duplicate_reply_missing_child_and_invalid_source_fail_explicitly(tmp_path):
    executable,config=child(tmp_path,"result=json.dumps(dict(rgb_stream=header,pixel_measurement={}))\nprint(result+'\\n'+result,flush=True)")
    observer=RGBObserver(executable,config,tmp_path/'duplicate')
    with pytest.raises(RuntimeError,match='extra output|unsolicited output'):
        with observer:
            observer.submit(np.zeros((2,2,3),np.uint8),metadata(width=2,height=2),{})
            wait_result(observer)
            time.sleep(.1)
            observer.poll()
    with pytest.raises(ValueError,match='executable'):
        with RGBObserver(tmp_path/'absent',config,tmp_path/'missing'):pass
    with pytest.raises(ValueError,match='timeout_s'):
        RGBObserver(executable,config,tmp_path/'bad-timeout',timeout_s=float('nan'))
    with RGBObserver(executable,config,tmp_path/'validation') as validation:
        with pytest.raises(ValueError,match='provenance'):
            validation.submit(np.zeros((2,2,3),np.uint8),dict(metadata(width=2,height=2),clock_domain='host'),{})
        with pytest.raises(ValueError,match='uint8'):
            validation.submit(np.zeros((2,2,3),np.float32),metadata(width=2,height=2),{})
        with pytest.raises(ValueError,match='32 MiB'):
            validation.submit(np.zeros((3500,3500,3),np.uint8),metadata(width=3500,height=3500),{})
    with pytest.raises(FileExistsError):
        with RGBObserver(executable,config,tmp_path/'validation'):pass
