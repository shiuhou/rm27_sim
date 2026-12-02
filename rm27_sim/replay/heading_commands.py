"""File-only heading diagnostics from original encoded-video detector results.

The fixed reference attitude and camera model are declared numerical hypotheses.
Recorded pixels never acquire simulation provenance or physical control validity.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
import time

from rm27_sim.autopilot.visual_heading import pixel_heading, rate_limited_yaw, rotation, wrap
from rm27_sim.replay.onboard_camera import CameraConfig


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _configuration(config, encoded):
    if (type(config.get('schema_version')) is not int or config['schema_version'] != 1 or
            not isinstance(config.get('assumptions'), str) or not config['assumptions'].strip()):
        raise ValueError('Declare schema_version=1 and diagnostic camera/attitude assumptions')
    camera = CameraConfig(**config['camera'])
    if (camera.width, camera.height) != (encoded['width'], encoded['height']):
        raise ValueError('Diagnostic camera must match native encoded image dimensions')
    rotation(config['reference_quaternion_wxyz'])
    for key in ('initial_yaw_rad', 'max_yaw_rate_deg_s', 'max_observation_age_s'):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{key} must be finite')
    if config['max_yaw_rate_deg_s'] <= 0 or config['max_observation_age_s'] < 0:
        raise ValueError('Require positive yaw rate and nonnegative observation age')
    if type(config['max_output_bytes']) is not int or config['max_output_bytes'] <= 0:
        raise ValueError('max_output_bytes must be a positive integer')
    return camera


def _pixel(record, frame, stamp_us, camera):
    """Admit only confirmed same-frame pixels; never promote source validity."""
    for key in ('schema_version', 'frame', 'timestamp_us', 'frame_step'):
        if type(record[key]) is not int:
            raise ValueError(f'Expected integer {key} at frame {frame}')
    if (record['schema_version'] != 2 or type(record['frame']) is not int or
            record['frame'] != frame or type(record['timestamp_us']) is not int or
            record['timestamp_us'] != stamp_us or record['frame_step'] != 1 or
            record['replay_pipeline'] != 'rgb' or
            record['replay_timestamps'] != 'nominal_source_fps' or
            record['replay_diagnostic_only'] is not True):
        raise ValueError(f'Invalid replay order, nominal time or provenance at frame {frame}')
    measurement = record['pixel_measurement']
    for key in ('selected_count', 'source_width', 'source_height', 'timestamp_us',
                'measurement_age_us', 'source_sequence', 'source_pts_raw'):
        if type(measurement[key]) is not int:
            raise ValueError(f'Expected integer pixel {key} at frame {frame}')
    for owner, names in ((record, ('predicted', 'safe_for_control', 'angles_valid', 'source_metadata_valid')),
                         (measurement, ('valid', 'new_measurement', 'tracker_confirmed',
                                        'source_metadata_valid', 'source_pts_valid', 'exposure_timestamp_valid'))):
        if any(type(owner[name]) is not bool for name in names):
            raise ValueError(f'Invalid boolean observation flags at frame {frame}')
    if (record['safe_for_control'] or record['angles_valid'] or record['source_metadata_valid'] or
            any(measurement[name] for name in
                ('source_metadata_valid', 'source_pts_valid', 'exposure_timestamp_valid')) or
            measurement['timestamp_source'] != 'detector_input_timestamp_us' or
            measurement['sequence_source'] != 'unavailable'):
        raise ValueError(f'Expected unqualified encoded-video observations at frame {frame}')
    if (record['predicted'] or not all(measurement[name] for name in
            ('valid', 'new_measurement', 'tracker_confirmed')) or
            measurement['selected_count'] != 1 or measurement['center']['valid'] is not True):
        return None
    if (measurement['kind'] != 'confirmed_pre_TemporalTracker_candidate' or
            measurement['coordinate_frame'] != 'source_image_pixel_centers' or
            measurement['source_width'] != camera.width or measurement['source_height'] != camera.height or
            measurement['timestamp_us'] != stamp_us or measurement['measurement_age_us'] != 0):
        raise ValueError(f'Confirmed pixel metadata mismatch at frame {frame}')
    point = [measurement['center'][axis] for axis in ('x', 'y')]
    if (any(isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) for value in point) or
            not 0 <= point[0] < camera.width or not 0 <= point[1] < camera.height):
        raise ValueError(f'Invalid confirmed pixel at frame {frame}')
    return point


def replay_heading_commands(manifest_path, clip_id, detections_path, config_path, output):
    """Verify inputs and stream one bounded diagnostic command per decoded frame.

    This consumes the existing detector JSONL, not the RGBObserver simulation
    protocol. No runtime, observer, vehicle state or network transport is created.
    """
    manifest_path, detections_path, config_path, output = map(
        lambda value: Path(value).resolve(), (manifest_path, detections_path, config_path, output))
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    manifest = json.loads(manifest_path.read_text())
    clips = [clip for clip in manifest['clips'] if clip['id'] == clip_id]
    if len(clips) != 1:
        raise ValueError(f'Expected one catalog entry for {clip_id}')
    clip = clips[0]
    encoded = clip['encoded_video']
    expected_frames, fps = encoded['reported_frame_count'], encoded['reported_fps']
    if (type(expected_frames) is not int or expected_frames <= 0 or isinstance(fps, bool) or
            not isinstance(fps, (int, float)) or not math.isfinite(fps) or not 0 < fps <= 250):
        raise ValueError('Invalid encoded-video frame count or nominal FPS')
    config = json.loads(config_path.read_text())
    camera = _configuration(config, encoded)
    video = (manifest_path.parent / clip['path']).resolve()
    if video.stat().st_size != clip['size_bytes'] or _sha256(video) != clip['sha256']:
        raise ValueError('Source video SHA-256/size mismatch')
    input_hash = _sha256(detections_path)
    summary = dict(status='INCOMPLETE', passed=False, complete=False, clip_id=clip_id,
        dataset_id=manifest['dataset_id'], source_kind='encoded_video', clock_domain='nominal_video',
        timing='round(frame * 1e6 / nominal FPS); not verified PTS, exposure or delivery age',
        output_kind='diagnostic_yaw_reference', output_frame='hypothetical local NED radians; positive clockwise',
        diagnostic_only=True, safe_for_control=False, hardware_qualification='NOT_RUN',
        physical_command_correctness='NOT_RUN: no matched calibration, mount or synchronized attitude',
        transport='none; file output only', attitude='fixed declared reference, never generated from output commands',
        config=config, encoded_video=encoded, capture=clip.get('capture'), limits=manifest.get('limits'),
        source_video_sha256=clip['sha256'], manifest_sha256=_sha256(manifest_path),
        detections_sha256=input_hash, configuration_sha256=_sha256(config_path),
        code_sha256={str(path.relative_to(Path(__file__).resolve().parents[2])): _sha256(path)
                     for path in (Path(__file__).resolve(),
                                  Path(__file__).resolve().parents[1] / 'autopilot/visual_heading.py',
                                  Path(__file__).resolve().parent / 'onboard_camera.py')},
        python=platform.python_version(), frames=0, output_bytes=0)
    output.mkdir(parents=True, exist_ok=False)
    summary_path = output / 'summary.json'
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    counts, digest = Counter(), hashlib.sha256()
    yaw, goal = wrap(config['initial_yaw_rad']), None
    last_observation_frame = last_observation_us = None
    previous_us = 0
    started, cpu_started = time.monotonic(), time.process_time()
    try:
        with detections_path.open('rb') as source, (output / 'commands.jsonl').open('xb') as commands:
            while raw := source.readline(256 * 1024 + 1):
                frame = summary['frames']
                if len(raw) > 256 * 1024 or not raw.endswith(b'\n'):
                    raise ValueError('Detector JSONL line exceeds limit or is truncated')
                if frame >= expected_frames:
                    raise ValueError('Detector output contains more frames than catalog')
                record = json.loads(raw)
                stamp_us = math.floor(frame * 1e6 / fps + .5)
                point = _pixel(record, frame, stamp_us, camera)
                if point is not None:
                    goal = pixel_heading(point, camera, config['reference_quaternion_wxyz'])
                    last_observation_us, last_observation_frame = stamp_us, frame
                    counts['fresh_confirmed_pixels'] += 1
                age = None if last_observation_us is None else (stamp_us-last_observation_us)/1e6
                fresh = age is not None and 0 <= age <= config['max_observation_age_s']
                old_yaw = yaw
                if fresh:
                    yaw = rate_limited_yaw(yaw, goal, math.radians(config['max_yaw_rate_deg_s']),
                                           (stamp_us-previous_us)/1e6)
                counts['predicted_frames_ignored'] += int(record['predicted'])
                counts['stale_hold_frames'] += int(not fresh)
                counts['fresh_reference_frames'] += int(fresh)
                counts['yaw_changes'] += int(abs(wrap(yaw-old_yaw)) > 1e-12)
                measurement = record['pixel_measurement']
                command = dict(frame=frame, nominal_timestamp_us=stamp_us, diagnostic_only=True,
                    safe_for_control=False, measurement_used=point is not None, pixel=point,
                    reference_fresh=fresh, observation_frame=last_observation_frame,
                    nominal_observation_age_s=age, goal_yaw_rad=goal, yaw_rad=yaw,
                    original_source={key: measurement[key] for key in
                        ('timestamp_us', 'measurement_age_us', 'source_sequence', 'source_pts_raw', 'source_metadata_valid', 'source_pts_valid',
                         'exposure_timestamp_valid', 'sequence_source', 'timestamp_source')})
                line = (json.dumps(command, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
                if summary['output_bytes'] + len(line) > config['max_output_bytes']:
                    raise ValueError('Diagnostic command byte limit reached')
                if commands.write(line) != len(line):
                    raise OSError('Short command file write')
                digest.update(line)
                summary['frames'] += 1
                summary['output_bytes'] += len(line)
                previous_us = stamp_us
        if summary['frames'] != expected_frames:
            raise ValueError('Detector output is incomplete relative to catalog')
        if _sha256(video) != clip['sha256'] or _sha256(detections_path) != input_hash:
            raise ValueError('An input changed during diagnostic replay')
        summary.update(status='PASS', passed=True, complete=True)
    except BaseException as exc:
        summary.update(status='FAIL', reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        summary.update(counts=dict(counts), ordered_command_sha256=digest.hexdigest(),
                       elapsed_wall_s=time.monotonic()-started, cpu_s=time.process_time()-cpu_started)
        try:
            summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
        except OSError:
            if summary['passed']:
                raise
    return summary
