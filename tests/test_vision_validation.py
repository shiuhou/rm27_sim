"""Exact shared raw recording -> original detector replay, including warmup."""
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

pytest.importorskip('rm27_tracking', reason='Install the validated shared tracking wheel')
from rm27_tracking.recording import RecordingWriter
from rm27_sim.replay.vision_observer import RGBObserver
from rm27_sim.replay.vision_validation import verify


INTEGRATION_ROOT = Path(os.environ.get('RM27_INTEGRATION_ROOT', Path(__file__).resolve().parents[3]))
DETECTOR_ROOT = INTEGRATION_ROOT / 'components/rm27_tracking_rk3576/detector'
NATIVE = DETECTOR_ROOT / 'build/video-replay/dart_rgb_stream'
PROFILE = DETECTOR_ROOT / 'tools/video_replay/simulation_green.conf'
pytestmark = pytest.mark.skipif(not NATIVE.is_file(), reason='Build the RK3576 Tracking dart_rgb_stream host target')


@pytest.fixture
def recorded(tmp_path):
    config = tmp_path/'simulation.conf'
    config.write_text(PROFILE.read_text() + '''
camera.width=128
camera.height=96
calibration.fx=68.55110432
calibration.fy=68.55110432
calibration.principal_x=63.5
calibration.principal_y=47.5
''')
    raw = tmp_path/'recording'
    writer = RecordingWriter(raw, 10*128*96*3)
    try:
        with RGBObserver(NATIVE, config, tmp_path/'original', timeout_s=2., max_completed_records=10) as observer:
            for index in range(10):
                epoch, sequence = divmod(index, 5)
                rgb = np.full((96, 128, 3), 20, np.uint8)
                cv2.circle(rgb, (72,40), 6, (10,235,10), -1)
                cv2.circle(rgb, (72,40), 1, (245,245,245), -1)
                metadata = dict(sequence=index, source_sequence=sequence, stream_id=epoch,
                    timestamp_ns=sequence*100_000_000, received_monotonic_ns=1_000_000_000+index*100_000_000,
                    source_kind='simulation', clock_domain='mujoco_simulation',
                    timestamp_semantic='simulation_state', driver_flags=0,
                    flight_phase='INITIALIZE' if sequence<3 else 'VISION',
                    format=dict(fourcc='RGB3', width=128, height=96, stride=384, sizeimage=rgb.nbytes))
                writer.append(rgb, metadata)
                if sequence == 2:
                    continue  # A recorded frame replaced before detector consumption.
                observer.submit(rgb, metadata, {})
                deadline = time.monotonic()+4
                while time.monotonic()<deadline:
                    if observer.poll() is not None:
                        break
                    time.sleep(.002)
                else:
                    pytest.fail('Original detector did not complete a fixture request')
        writer.finish(complete=True)
    finally:
        if not writer.closed:
            writer.finish(complete=False, reason='fixture_failed')
    return raw/'manifest.json', tmp_path/'original/results.jsonl', config


def test_raw_rgb_replay_preserves_warmup_gaps_restart_and_deterministic_measurements(recorded,tmp_path,monkeypatch):
    manifest, results, config = recorded
    monkeypatch.setattr('rm27_tracking.recording.monotonic_ns', lambda: 9_000_000_000_000_000_000)
    output = tmp_path/'validation'
    report = verify(manifest, results, NATIVE, config, output)
    assert report['passed'] and report['status']=='PASS'
    assert report['recording_frames']==10 and report['compared_requests']==8
    assert report['skipped_recorded_frames']==2 and report['recording']['streams']==2
    assert report['confirmed_measurements']>=2
    assert report['expected_estimates_sha256']==report['replay_estimates_sha256']
    assert report['original_inputs_unchanged']
    assert report['observer']['completed']==8 and report['observer']['completed_records']==0
    assert not report['observer']['replaced_frames'] and not report['observer']['replaced_results']
    assert not report['observer']['worker_alive'] and report['observer']['results_closed']
    assert not (output/'observer/results.jsonl').exists()
    assert json.loads((output/'summary.json').read_text())==report
    saved=(output/'summary.json').read_bytes()
    with pytest.raises(FileExistsError):
        verify(manifest, results, NATIVE, config, output)
    assert (output/'summary.json').read_bytes()==saved


@pytest.mark.parametrize('corruption', ['pixel', 'json_type', 'rgb_hash', 'duplicate', 'missing_warmup', 'truncated', 'payload', 'incomplete'])
def test_inexact_or_incomplete_evidence_cannot_pass(recorded,tmp_path,corruption):
    manifest, results, config = recorded
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    if corruption=='pixel':
        rows[-1]['estimate']['pixel_measurement']['center']['x']+=1
    elif corruption=='json_type':
        rows[-1]['estimate']['pixel_measurement']['new_measurement']=1
    elif corruption=='rgb_hash':
        rows[0]['rgb_sha256']='0'*64
    elif corruption=='duplicate':
        rows.insert(1, rows[0])
    elif corruption=='missing_warmup':
        rows.pop(0)
    elif corruption=='payload':
        with (manifest.parent/'payload.bin').open('r+b') as stream:
            stream.write(bytes([21]))
    elif corruption=='incomplete':
        data=json.loads(manifest.read_text());data['complete']=False
        manifest.write_text(json.dumps(data))
    results.write_text('\n'.join(json.dumps(row) for row in rows) +
                       ('' if corruption=='truncated' else '\n'))
    output=tmp_path/'failure'
    with pytest.raises((ValueError, RuntimeError)):
        verify(manifest, results, NATIVE, config, output)
    report=json.loads((output/'summary.json').read_text())
    assert report['status']=='FAIL' and report['passed'] is False
    if 'observer' in report:
        assert not report['observer']['worker_alive']
