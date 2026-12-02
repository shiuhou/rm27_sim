"""Actual MuJoCo pixels must survive the shared raw recording/replay path."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import mujoco
import numpy as np
import pytest

from rm27_sim.integration.field import current_field as verified_field
from rm27_sim.replay import camera_recording

pytest.importorskip('rm27_tracking', reason='Install the validated rm27-tracking wheel for camera-data tests')
from rm27_tracking.recording import RecordingSource, RecordingWriteError, RecordingWriter


@pytest.fixture
def fixture_field(tmp_path, monkeypatch):
    field = tmp_path / 'field'
    field.mkdir()
    model = field / 'model.xml'
    model.write_text('''<mujoco model="camera_pixel_fixture">
      <visual><global offwidth="160" offheight="120"/>
        <headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>
        <map znear="0.01"/></visual>
      <statistic center="0 0 0" extent="2"/>
      <worldbody>
        <geom name="upper_red" type="box" pos="0 0 .55" size=".32 .32 .22" rgba="1 0 0 1"/>
        <geom name="lower_blue" type="box" pos="0 0 -.55" size=".32 .32 .22" rgba="0 0 1 1"/>
      </worldbody>
    </mujoco>''')
    manifest = field / 'assembly_manifest.json'
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({'runtime_hashes': {'model.xml': digest}}))
    selection = tmp_path / 'field.json'
    selection.write_text(json.dumps({'path': str(model), 'source_commit': 'fixture',
                                    'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()}))
    monkeypatch.setattr(camera_recording, 'current_field', lambda: verified_field(config=selection))
    return model


def configuration(tmp_path, **overrides):
    values = dict(width=160, height=120, fps=30.0, frames=4,
                  max_payload_bytes=1024 * 1024, distance_scale=1.5,
                  elevation_deg=-20.0, azimuth_start_deg=135.0, azimuth_end_deg=165.0)
    values.update(overrides)
    path = tmp_path / 'camera.json'
    path.write_text(json.dumps(values))
    return path


def rows(output):
    return [json.loads(line) for line in (output / 'recording' / 'frames.jsonl').read_text().splitlines()]


def test_rendered_pixels_round_trip_and_preview_orientation(tmp_path, monkeypatch, fixture_field):
    observed = []
    render = mujoco.Renderer.render

    def observe(renderer, *args, **kwargs):
        image = render(renderer, *args, **kwargs)
        observed.append(image.copy())
        return image

    monkeypatch.setattr(mujoco.Renderer, 'render', observe)
    # Camera-only recording must not advance the physics engine.
    monkeypatch.setattr(mujoco, 'mj_step', lambda *args, **kwargs: pytest.fail('physics advanced'))
    source_digest = hashlib.sha256(fixture_field.read_bytes()).hexdigest()
    output = tmp_path / 'capture'
    summary = camera_recording.record_camera(configuration(tmp_path), output)
    assert summary['passed'] and summary['complete']
    assert summary['recorded_frames'] == summary['rendered_frames'] == 4
    assert json.loads((output / 'summary.json').read_text()) == summary
    frames = list(RecordingSource(output / 'recording'))
    assert len(frames) == len(observed) == 4
    indexed = rows(output)
    assert [row['payload_offset'] for row in indexed] == [i * 160 * 120 * 3 for i in range(4)]
    for image, frame, row in zip(observed, frames, indexed):
        np.testing.assert_array_equal(frame.image, image[:, :, ::-1])
        assert row['sha256'] == hashlib.sha256(image.tobytes()).hexdigest()
        assert row['format']['fourcc'] == 'RGB3'
        assert row['format']['stride'] == 160 * 3
        assert row['format']['sizeimage'] == 160 * 120 * 3
        assert row['bytesused'] == 160 * 120 * 3
        assert frame.image.flags.owndata
    # The fixture establishes image orientation independently of its saved bytes.
    image = observed[0].astype(np.int16)
    red = (image[:, :, 0] > 100) & (image[:, :, 0] > image[:, :, 2] + 50)
    blue = (image[:, :, 2] > 100) & (image[:, :, 2] > image[:, :, 0] + 50)
    assert red.sum() > 20 and blue.sum() > 20
    assert np.nonzero(red)[0].mean() < np.nonzero(blue)[0].mean()
    for name, index in (('first', 0), ('middle', 2), ('last', 3)):
        preview = cv2.imread(str(output / f'{name}.png'))
        np.testing.assert_array_equal(preview, frames[index].image)
    assert hashlib.sha256(fixture_field.read_bytes()).hexdigest() == source_digest


def test_simulation_and_replay_clocks_remain_separate(tmp_path, monkeypatch, fixture_field):
    output = tmp_path / 'capture'
    camera_recording.record_camera(configuration(tmp_path), output)
    indexed = rows(output)
    stamps = [round(i * 1e9 / 30.0) for i in range(4)]
    assert [row['timestamp_ns'] for row in indexed] == stamps
    assert [row['source_sequence'] for row in indexed] == list(range(4))
    assert [row['sequence'] for row in indexed] == list(range(4))
    for row in indexed:
        assert row['source_kind'] == 'simulation'
        assert row['clock_domain'] == 'mujoco_simulation'
        assert row['timestamp_semantic'] == 'render_schedule'
        assert row['stream_id'] == row['driver_flags'] == 0
        assert row['driver_metadata_available'] is False
        assert row['host_render_started_monotonic_ns'] <= row['host_render_ended_monotonic_ns']
        assert row['received_monotonic_ns'] >= row['host_render_ended_monotonic_ns']
        assert {'lookat', 'distance', 'azimuth_deg', 'elevation_deg',
                'position_world_m', 'R_world_from_camera'} <= row['camera'].keys()
        rotation = np.asarray(row['camera']['R_world_from_camera'])
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-6)
    for epoch in (123, 9_000_000_000_000_000_000):
        monkeypatch.setattr('rm27_tracking.recording.monotonic_ns', lambda: epoch)
        frames = list(RecordingSource(output / 'recording'))
        assert [frame.timestamp_ns for frame in frames] == stamps
        assert [frame.replay_received_monotonic_ns for frame in frames] == [epoch] * 4
        for frame, row in zip(frames, indexed):
            assert frame.original_received_monotonic_ns == row['received_monotonic_ns']
            assert frame.received_monotonic_ns == row['received_monotonic_ns']
            assert frame.acquisition_metadata == row


@pytest.mark.parametrize('values', [dict(width=0), dict(width=True), dict(height=-1),
                                      dict(width=65536), dict(height=65536),
                                      dict(fps=0), dict(fps=float('nan')), dict(frames=0),
                                      dict(frames=True), dict(max_payload_bytes=0),
                                      dict(distance_scale=-1), dict(elevation_deg=float('inf')),
                                      dict(unrecognized=True)])
def test_invalid_configuration_has_no_output(tmp_path, fixture_field, values):
    output = tmp_path / 'capture'
    with pytest.raises((ValueError, TypeError)):
        camera_recording.record_camera(configuration(tmp_path, **values), output)
    assert not output.exists()


def test_existing_output_is_never_overwritten(tmp_path, fixture_field):
    output = tmp_path / 'capture'
    output.mkdir()
    marker = output / 'user-evidence.txt'
    marker.write_text('keep this')
    with pytest.raises(FileExistsError):
        camera_recording.record_camera(configuration(tmp_path), output)
    assert list(output.iterdir()) == [marker]
    assert marker.read_text() == 'keep this'


def test_unverified_source_is_rejected_before_output(tmp_path, fixture_field):
    fixture_field.write_text('<mujoco model="unreviewed"/>')
    output = tmp_path / 'capture'
    with pytest.raises(ValueError, match='asset changed'):
        camera_recording.record_camera(configuration(tmp_path), output)
    assert not output.exists()


def test_payload_limit_retains_only_complete_frame_prefix(tmp_path, fixture_field):
    frame_bytes = 160 * 120 * 3
    output = tmp_path / 'capture'
    summary = camera_recording.record_camera(configuration(tmp_path, max_payload_bytes=2 * frame_bytes), output)
    assert summary['passed'] is summary['complete'] is False
    assert summary['reason'] == 'payload_byte_limit'
    assert summary['recorded_frames'] == 2
    manifest = json.loads((output / 'recording' / 'manifest.json').read_text())
    assert manifest['complete'] is False
    assert manifest['payload_bytes'] == (output / 'recording' / 'payload.bin').stat().st_size == 2 * frame_bytes
    with pytest.raises(ValueError, match='incomplete'):
        RecordingSource(output / 'recording')
    assert len(list(RecordingSource(output / 'recording', allow_incomplete=True))) == 2


@pytest.mark.parametrize('failure', ['render', 'write'])
def test_runtime_failure_retains_evidence_and_closes_resources(tmp_path, monkeypatch, fixture_field, failure):
    render = mujoco.Renderer.render
    append = RecordingWriter.append
    close = mujoco.Renderer.close
    writers, renderers, closed = [], [], []

    def tracked_render(renderer, *args, **kwargs):
        renderers.append(renderer)
        if failure == 'render' and len(renderers) == 2:
            raise RuntimeError('injected render failure')
        return render(renderer, *args, **kwargs)

    def tracked_append(writer, payload, metadata):
        writers.append(writer)
        if failure == 'write' and len(writers) == 2:
            raise RecordingWriteError('injected write failure')
        return append(writer, payload, metadata)

    def tracked_close(renderer):
        closed.append(renderer)
        return close(renderer)

    monkeypatch.setattr(mujoco.Renderer, 'render', tracked_render)
    monkeypatch.setattr(mujoco.Renderer, 'close', tracked_close)
    monkeypatch.setattr(RecordingWriter, 'append', tracked_append)
    output = tmp_path / 'capture'
    with pytest.raises(RuntimeError, match=f'injected {failure} failure'):
        camera_recording.record_camera(configuration(tmp_path), output)
    assert writers and all(writer.closed for writer in writers)
    assert renderers and renderers[0] in closed
    manifest = json.loads((output / 'recording' / 'manifest.json').read_text())
    assert manifest['complete'] is False and manifest['frame_count'] == 1
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['passed'] is summary['complete'] is False
    assert len(list(RecordingSource(output / 'recording', allow_incomplete=True))) == 1


def test_final_summary_failure_keeps_persisted_run_incomplete(tmp_path, monkeypatch, fixture_field):
    publish = camera_recording._publish_summary

    def fail_completion(output, summary):
        if summary['passed']:
            raise OSError('injected completion publication failure')
        return publish(output, summary)

    monkeypatch.setattr(camera_recording, '_publish_summary', fail_completion)
    output = tmp_path / 'capture'
    with pytest.raises(OSError, match='injected completion publication failure'):
        camera_recording.record_camera(configuration(tmp_path), output)
    retained = json.loads((output / 'summary.json').read_text())
    assert retained['passed'] is retained['complete'] is False
    assert retained['recorded_frames'] == 4
    # Completed payload writes remain independently verifiable even when the
    # enclosing run cannot publish its final result.
    manifest = json.loads((output / 'recording' / 'manifest.json').read_text())
    assert manifest['complete'] is True and manifest['frame_count'] == 4
    assert len(list(RecordingSource(output / 'recording'))) == 4


def test_summary_failure_preserves_original_render_exception(tmp_path, monkeypatch, fixture_field):
    publish, render = camera_recording._publish_summary, mujoco.Renderer.render
    rendered = 0

    def fail_second_render(renderer, *args, **kwargs):
        nonlocal rendered
        rendered += 1
        if rendered == 2:
            raise RuntimeError('original render failure')
        return render(renderer, *args, **kwargs)

    def fail_error_publication(output, summary):
        if 'original render failure' in summary['reason']:
            raise OSError('secondary summary failure')
        return publish(output, summary)

    monkeypatch.setattr(mujoco.Renderer, 'render', fail_second_render)
    monkeypatch.setattr(camera_recording, '_publish_summary', fail_error_publication)
    output = tmp_path / 'capture'
    with pytest.raises(RuntimeError, match='original render failure') as caught:
        camera_recording.record_camera(configuration(tmp_path), output)
    assert any('secondary summary failure' in note for note in caught.value.__notes__)
    retained = json.loads((output / 'summary.json').read_text())
    assert retained['passed'] is retained['complete'] is False
    manifest = json.loads((output / 'recording' / 'manifest.json').read_text())
    assert manifest['complete'] is False and manifest['frame_count'] == 1
    assert len(list(RecordingSource(output / 'recording', allow_incomplete=True))) == 1


@pytest.mark.parametrize('case, message', [('missing', 'No such file'),
                                         ('malformed', 'Expecting'),
                                         ('invalid', 'fps must')])
def test_cli_configuration_failures_are_clear_and_do_not_create_output(tmp_path, case, message):
    config = tmp_path / 'camera.json'
    if case == 'malformed':
        config.write_text('{')
    elif case == 'invalid':
        config.write_text(json.dumps({'fps': 0}))
    output = tmp_path / 'capture'
    result = subprocess.run([sys.executable, '-m', 'rm27_sim', 'record-camera',
                             '--config', str(config), '--output', str(output)],
                            cwd=Path(__file__).resolve().parents[1],
                            text=True, capture_output=True, timeout=20)
    assert result.returncode == 1
    assert 'camera recording failed:' in result.stderr and message in result.stderr
    assert 'Traceback' not in result.stderr and 'UnboundLocalError' not in result.stderr
    assert not output.exists()


def test_cli_reports_mujoco_fatal_error_without_traceback(tmp_path, monkeypatch, capsys):
    from rm27_sim.__main__ import main

    def fatal(*args, **kwargs):
        raise mujoco.FatalError('injected renderer fatal error')

    monkeypatch.setattr(camera_recording, 'record_camera', fatal)
    output = tmp_path / 'capture'
    monkeypatch.setattr(sys, 'argv', ['rm27_sim', 'record-camera', '--config', str(tmp_path / 'camera.json'),
                                    '--output', str(output)])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 1
    error = capsys.readouterr().err
    assert 'camera recording failed: injected renderer fatal error' in error
    assert 'Traceback' not in error
    assert not output.exists()


def test_optional_tracking_dependency_error_gives_install_instruction(tmp_path, monkeypatch):
    import builtins

    original_import = builtins.__import__

    def without_tracking(name, *args, **kwargs):
        if name == 'rm27_tracking.recording':
            raise ModuleNotFoundError("No module named 'rm27_tracking'")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_tracking)
    output = tmp_path / 'capture'
    with pytest.raises(RuntimeError, match='requires the validated rm27-tracking wheel;.*python -m pip install'):
        camera_recording.record_camera(configuration(tmp_path), output)
    assert not output.exists()
