"""Original-detector JSONL -> file-only heading diagnostics, with declared hypotheses."""
import hashlib
import json
import math
from pathlib import Path
import socket
import subprocess
import tracemalloc

import pytest

from rm27_sim.replay.heading_commands import replay_heading_commands


def detection(frame, *, fps=10., pixel=(439.5, 239.5), **changes):
    stamp = math.floor(frame * 1e6 / fps + .5)
    result = dict(schema_version=2, frame=frame, timestamp_us=stamp, frame_step=1,
        replay_pipeline='rgb', replay_timestamps='nominal_source_fps',
        replay_diagnostic_only=True, predicted=False, safe_for_control=False,
        angles_valid=False, source_metadata_valid=False,
        pixel_measurement=dict(valid=True, new_measurement=True, tracker_confirmed=True,
            selected_count=1, center=dict(valid=True, x=pixel[0], y=pixel[1]),
            kind='confirmed_pre_TemporalTracker_candidate',
            coordinate_frame='source_image_pixel_centers', source_width=640, source_height=480,
            timestamp_us=stamp, measurement_age_us=0, source_sequence=0, source_pts_raw=0,
            source_metadata_valid=False, source_pts_valid=False, exposure_timestamp_valid=False,
            sequence_source='unavailable', timestamp_source='detector_input_timestamp_us'))
    result.update(changes)
    return result


@pytest.fixture
def source(tmp_path):
    """Only the detector outputs are decoded here; video bytes remain immutable."""
    video = tmp_path / 'source.mp4'
    video.write_bytes(b'Immutable encoded-video stand-in; this runner must not decode it.\n')
    video.chmod(0o444)
    digest = hashlib.sha256(video.read_bytes()).hexdigest()
    manifest = dict(dataset_id='unit-encoded-video', limits={'capture_timing': 'unverified'},
        clips=[dict(id='clip01', path=video.name, size_bytes=video.stat().st_size, sha256=digest,
            capture={'sensor': 'unverified', 'exposure_us': None},
            encoded_video=dict(width=640, height=480, reported_fps=10., reported_frame_count=1))])
    config = dict(schema_version=1,
        assumptions='Numerical camera and fixed reference attitude only; no physical calibration.',
        camera=dict(width=640, height=480, vertical_fov_degrees=90.,
                    xyaxes=[0., -1., 0., 0., 0., 1.], position_body_m=[0., 0., 0.]),
        reference_quaternion_wxyz=[1., 0., 0., 0.], initial_yaw_rad=0.,
        max_yaw_rate_deg_s=30., max_observation_age_s=.3, max_output_bytes=8*1024*1024)
    return dict(root=tmp_path, video=video, digest=digest, manifest=manifest, config=config)


def inputs(source, records, *, fps=10., frames=None):
    manifest_path = source['root'] / 'manifest.json'
    detection_path = source['root'] / 'detections.jsonl'
    config_path = source['root'] / 'diagnostic.json'
    count = 0
    with detection_path.open('w') as stream:
        for record in records:
            stream.write(json.dumps(record, separators=(',', ':')) + '\n')
            count += 1
    encoded = source['manifest']['clips'][0]['encoded_video']
    encoded.update(reported_fps=fps, reported_frame_count=count if frames is None else frames)
    manifest_path.write_text(json.dumps(source['manifest']))
    config_path.write_text(json.dumps(source['config']))
    return manifest_path, 'clip01', detection_path, config_path


def commands(output):
    return [json.loads(line) for line in (output / 'commands.jsonl').read_text().splitlines()]


@pytest.mark.parametrize('x,expected', [
    (439.5, math.atan(.5)), (199.5, -math.atan(.5)), (319.5, 0.),
])
def test_replay_projects_native_pixels_and_bounds_heading_rate(source,x,expected):
    args = inputs(source, (detection(i,pixel=(x,239.5)) for i in range(12)))
    output = source['root'] / 'diagnostics'
    summary = replay_heading_commands(*args,output)
    rows = commands(output)
    assert summary['passed'] and summary['complete'] and summary['frames'] == 12
    assert rows[0]['yaw_rad'] == 0.  # No elapsed video time at the initial frame.
    assert all(row['goal_yaw_rad'] == pytest.approx(expected) for row in rows)
    assert rows[-1]['yaw_rad'] == pytest.approx(expected)
    for previous,current in zip(rows,rows[1:]):
        assert abs(current['yaw_rad']-previous['yaw_rad']) <= math.radians(3.)+1e-12
    assert summary['counts']['fresh_confirmed_pixels'] == 12
    assert summary['transport'] == 'none; file output only'
    assert hashlib.sha256(source['video'].read_bytes()).hexdigest() == source['digest']


def test_explicit_reference_attitude_is_used_without_output_feedback(source):
    angle = math.radians(20.)
    source['config']['reference_quaternion_wxyz'] = [math.cos(angle/2),0.,0.,math.sin(angle/2)]
    args = inputs(source,(detection(i,pixel=(319.5,239.5)) for i in range(12)))
    output = source['root'] / 'reference'
    replay_heading_commands(*args,output)
    rows = commands(output)
    assert all(row['goal_yaw_rad'] == pytest.approx(angle) for row in rows)
    assert rows[-1]['yaw_rad'] == pytest.approx(angle)


def test_predictions_ambiguous_and_unconfirmed_pixels_do_not_refresh_reference(source):
    source['config']['max_observation_age_s'] = .15
    records = [detection(i,fps=20.) for i in range(80)]
    for index,row in enumerate(records[1:]):
        measurement = row['pixel_measurement']
        kind = index % 4
        if kind == 0:
            row['predicted'] = True
        elif kind == 1:
            measurement['selected_count'] = 2
        elif kind == 2:
            measurement['tracker_confirmed'] = False
        else:
            measurement['new_measurement'] = False
    args = inputs(source,records,fps=20.)
    output = source['root'] / 'stale'
    summary = replay_heading_commands(*args,output)
    rows = commands(output)
    assert [row['frame'] for row in rows if row['measurement_used']] == [0]
    assert all(row['observation_frame'] == 0 for row in rows)
    assert rows[3]['reference_fresh'] and not rows[4]['reference_fresh']
    assert rows[3]['yaw_rad'] == pytest.approx(math.radians(4.5))
    assert all(row['yaw_rad'] == rows[3]['yaw_rad'] for row in rows[4:])
    assert summary['counts']['fresh_confirmed_pixels'] == 1
    assert summary['counts']['predicted_frames_ignored'] == 20
    assert summary['counts']['stale_hold_frames'] == 76


def test_no_confirmed_pixel_holds_initial_heading_and_never_creates_transport(source,monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('Offline diagnostics created a network or subprocess transport')
    monkeypatch.setattr(socket,'socket',forbidden)
    monkeypatch.setattr(subprocess,'Popen',forbidden)
    source['config']['initial_yaw_rad'] = .2
    records = [detection(i) for i in range(20)]
    for row in records:
        row['pixel_measurement']['valid'] = False
    args = inputs(source,records)
    output = source['root'] / 'without-observations'
    summary = replay_heading_commands(*args,output)
    rows = commands(output)
    assert all(row['yaw_rad'] == pytest.approx(.2) and row['goal_yaw_rad'] is None for row in rows)
    assert all(row['observation_frame'] is None and not row['reference_fresh'] for row in rows)
    assert summary['counts']['stale_hold_frames'] == 20


def test_repeat_is_deterministic_and_encoded_provenance_is_never_promoted(source):
    records = [detection(i) for i in range(12)]
    for row in records:
        row['pixel_measurement'].update(source_sequence=117,source_pts_raw=222)
    args = inputs(source,records)
    outputs = [source['root'] / name for name in ('pass1','pass2')]
    summaries = [replay_heading_commands(*args,output) for output in outputs]
    assert (outputs[0]/'commands.jsonl').read_bytes() == (outputs[1]/'commands.jsonl').read_bytes()
    assert summaries[0]['ordered_command_sha256'] == summaries[1]['ordered_command_sha256']
    assert summaries[0]['ordered_command_sha256'] == hashlib.sha256((outputs[0]/'commands.jsonl').read_bytes()).hexdigest()
    for summary in summaries:
        assert summary['source_kind'] == 'encoded_video'
        assert summary['clock_domain'] == 'nominal_video'
        assert summary['diagnostic_only'] and not summary['safe_for_control']
        assert summary['hardware_qualification'] == 'NOT_RUN'
        assert summary['config']['assumptions'] == source['config']['assumptions']
        assert summary['capture'] == source['manifest']['clips'][0]['capture']
        assert summary['source_video_sha256'] == source['digest']
    for row in commands(outputs[0]):
        original = row['original_source']
        keys = ('source_sequence','source_pts_raw','source_metadata_valid','source_pts_valid',
                'exposure_timestamp_valid','sequence_source','timestamp_source','timestamp_us','measurement_age_us')
        assert original == {key:records[row['frame']]['pixel_measurement'][key] for key in keys}
        assert not any(original[key] for key in ('source_metadata_valid','source_pts_valid','exposure_timestamp_valid'))
        assert original['timestamp_source'] == 'detector_input_timestamp_us'
        assert original['sequence_source'] == 'unavailable'
        assert row['diagnostic_only'] and not row['safe_for_control']


@pytest.mark.parametrize('owner,key,value', [
    ('record','frame',0), ('record','timestamp_us',100_001),
    ('record','frame',True), ('record','frame',1.),
    ('record','timestamp_us',100_000.), ('record','frame_step',True),
    ('record','source_metadata_valid',True), ('record','safe_for_control',True),
    ('measurement','timestamp_us',0), ('measurement','source_width',320),
    ('measurement','selected_count',True), ('measurement','source_width',640.),
    ('measurement','timestamp_us',100_000.), ('measurement','measurement_age_us',False),
    ('measurement','source_sequence',0.), ('measurement','source_pts_raw',False),
    ('measurement','source_pts_valid',True),
    ('center','x',640.), ('center','x',float('nan')), ('center','y',-1.),
])
def test_invalid_order_time_provenance_or_pixels_leave_only_verified_command_prefix(source,owner,key,value):
    records = [detection(i) for i in range(3)]
    target = {'record':records[1],'measurement':records[1]['pixel_measurement'],
              'center':records[1]['pixel_measurement']['center']}[owner]
    target[key] = value
    args = inputs(source,records)
    output = source['root'] / 'invalid-record'
    with pytest.raises(ValueError):
        replay_heading_commands(*args,output)
    summary = json.loads((output/'summary.json').read_text())
    assert summary['status'] == 'FAIL' and not summary['complete'] and not summary['passed']
    assert summary['frames'] == 1
    assert [row['frame'] for row in commands(output)] == [0]


@pytest.mark.parametrize('corruption', ['missing-frame','extra-frame','missing-newline','malformed','overlong'])
def test_truncated_or_corrupted_input_is_not_declared_complete(source,corruption):
    args = inputs(source,[detection(i) for i in range(3)])
    path = args[2]
    lines = path.read_bytes().splitlines(keepends=True)
    if corruption == 'missing-frame':
        path.write_bytes(b''.join(lines[:-1]))
    elif corruption == 'extra-frame':
        with path.open('ab') as stream:
            stream.write(json.dumps(detection(3)).encode()+b'\n')
    elif corruption == 'missing-newline':
        path.write_bytes(b''.join(lines)[:-1])
    elif corruption == 'malformed':
        path.write_bytes(lines[0]+b'{\n')
    else:
        path.write_bytes(lines[0]+b' '* (256*1024)+b'\n')
    output = source['root'] / 'corrupt'
    with pytest.raises(ValueError):
        replay_heading_commands(*args,output)
    summary = json.loads((output/'summary.json').read_text())
    assert summary['status'] == 'FAIL' and not summary['complete']
    assert summary['frames'] == len(commands(output))
    assert summary['frames'] <= 3


def test_output_byte_limit_retains_complete_prefix_and_existing_directory_is_never_overwritten(source):
    args = inputs(source,[detection(i) for i in range(4)])
    baseline = source['root'] / 'baseline'
    replay_heading_commands(*args,baseline)
    first_line = (baseline/'commands.jsonl').read_bytes().splitlines(keepends=True)[0]
    source['config']['max_output_bytes'] = len(first_line)+1
    args[3].write_text(json.dumps(source['config']))
    output = source['root'] / 'limited'
    with pytest.raises(ValueError,match='byte limit'):
        replay_heading_commands(*args,output)
    summary = json.loads((output/'summary.json').read_text())
    assert summary['status'] == 'FAIL' and summary['frames'] == 1
    assert summary['output_bytes'] == len(first_line)
    assert (output/'commands.jsonl').read_bytes() == first_line
    before = {path.name:path.read_bytes() for path in output.iterdir()}
    with pytest.raises(FileExistsError):
        replay_heading_commands(*args,output)
    assert before == {path.name:path.read_bytes() for path in output.iterdir()}


def test_write_failure_retains_written_prefix_and_failure_summary(source,monkeypatch):
    args = inputs(source,[detection(i) for i in range(4)])
    original_open = Path.open

    class FailingWriter:
        def __init__(self,stream):
            self.stream,self.count = stream,0
        def __enter__(self):
            self.stream.__enter__()
            return self
        def __exit__(self,*args):
            return self.stream.__exit__(*args)
        def write(self,line):
            self.count += 1
            if self.count == 2:
                raise OSError('simulated full storage')
            return self.stream.write(line)

    def open_with_failure(path,*args,**kwargs):
        stream = original_open(path,*args,**kwargs)
        if path.name == 'commands.jsonl' and args and args[0] == 'xb':
            return FailingWriter(stream)
        return stream

    monkeypatch.setattr(Path,'open',open_with_failure)
    output = source['root'] / 'write-failure'
    with pytest.raises(OSError,match='full storage'):
        replay_heading_commands(*args,output)
    summary = json.loads((output/'summary.json').read_text())
    assert summary['status'] == 'FAIL' and not summary['complete']
    assert summary['frames'] == 1 and [row['frame'] for row in commands(output)] == [0]
    assert summary['output_bytes'] == (output/'commands.jsonl').stat().st_size


@pytest.mark.parametrize('key,value', [
    ('schema_version',True), ('assumptions',''), ('assumptions',['not a declaration']),
    ('reference_quaternion_wxyz',[0.,0.,0.,0.]),
    ('max_yaw_rate_deg_s',0.), ('max_observation_age_s',-.1),
    ('max_observation_age_s',True), ('max_output_bytes',True),
])
def test_invalid_assumptions_or_configuration_fail_before_output_creation(source,key,value):
    source['config'][key] = value
    args = inputs(source,[detection(0)])
    output = source['root'] / 'invalid-config'
    with pytest.raises(ValueError):
        replay_heading_commands(*args,output)
    assert not output.exists()


def test_source_hash_and_native_size_are_checked_before_output_creation(source):
    args = inputs(source,[detection(0)])
    output = source['root'] / 'wrong-source'
    source['manifest']['clips'][0]['sha256'] = '0'*64
    args[0].write_text(json.dumps(source['manifest']))
    with pytest.raises(ValueError,match='SHA-256'):
        replay_heading_commands(*args,output)
    assert not output.exists()
    source['manifest']['clips'][0]['sha256'] = source['digest']
    args[0].write_text(json.dumps(source['manifest']))
    source['config']['camera']['width'] = 320
    args[3].write_text(json.dumps(source['config']))
    with pytest.raises(ValueError,match='native encoded image'):
        replay_heading_commands(*args,output)
    assert not output.exists()


def test_long_stale_stream_has_bounded_python_memory_and_no_reference_drift(source):
    source['config']['max_observation_age_s'] = .15
    def records():
        for frame in range(6000):
            row = detection(frame,fps=20.)
            row['pixel_measurement']['valid'] = frame == 0
            yield row
    args = inputs(source,records(),fps=20.)
    assert args[2].stat().st_size > 4*1024*1024
    output = source['root'] / 'long-stream'
    tracemalloc.start()
    try:
        summary = replay_heading_commands(*args,output)
        _,peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4*1024*1024  # Streaming storage/hash buffers, below whole input size.
    assert summary['passed'] and summary['frames'] == 6000
    assert summary['counts']['fresh_confirmed_pixels'] == 1
    assert summary['counts']['stale_hold_frames'] == 5996
    with (output/'commands.jsonl').open() as stream:
        for row in map(json.loads,stream):
            if row['frame'] >= 4:
                assert not row['reference_fresh'] and row['yaw_rad'] == pytest.approx(math.radians(4.5))
