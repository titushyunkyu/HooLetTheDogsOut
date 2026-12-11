"""Play a recorded session through either of the existing radar dashboards."""

import argparse
import csv
import heapq
import json
import math
import sys
import tempfile
import threading
import time
from itertools import chain
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.dashboard.dashboard_rendering import open_dashboard


class LiveReplayTimeline:
    """Collect the displayable part of each chronological tracker snapshot."""

    def __init__(self):
        self.frames = []
        self.watchdog = []
        self.has_tracking = False

    @staticmethod
    def display_state(state):
        fields = ('running', 'error', 'frame_num', 'imu_status', 'imu_samples', 'alert_decision')
        snapshot = {key: state[key] for key in fields if key in state}
        tracking = state['object_tracking']
        snapshot['object_tracking'] = None
        if tracking is None:
            snapshot['points'] = [point[:2] for point in state.get('points', [])]
            return snapshot

        plot_fields = ('frame_num', 'mover_points', 'displayed_object_count', 'quality',
                       'compensation_trusted', 'compensation_reason')
        plot = {key: tracking[key] for key in plot_fields if key in tracking}
        plot['frame_points'] = [point[:2] for point in tracking.get('frame_points', [])]
        marker_fields = ('xyz', 'track_id', 'status', 'display_state')
        for name in ('object_points', 'tentative_points'):
            plot[name] = [{key: point[key] for key in marker_fields}
                          for point in tracking.get(name, [])]
        track_fields = ('id', 'confirmed', 'status', 'display_state', 'distance_m',
                        'lateral_m', 'forward_m', 'measurement_age_s')
        plot['tracks'] = [{key: track[key] for key in track_fields}
                          for track in tracking.get('tracks', [])]
        snapshot['object_tracking'] = plot
        return snapshot

    def capture(self, elapsed, state):
        tracking = state['object_tracking']
        frame = state['frame_num'] if tracking is None else tracking['frame_num']
        if tracking is not None and not self.has_tracking:
            self.has_tracking = True
            # swap out the raw warm-up frames
            while self.frames and self.frame_number(self.frames[-1]['state']) >= frame:
                self.frames.pop()
        if not self.frames or self.frame_number(self.frames[-1]['state']) != frame:
            self.frames.append(dict(t=elapsed, state=self.display_state(state)))

    @staticmethod
    def frame_number(state):
        tracking = state['object_tracking']
        return state['frame_num'] if tracking is None else tracking['frame_num']


def radar_frames(session):
    from src.radar_uart import decode_frame, packets_from_file
    from src.ti_target_decode import parse_ti_target_tlvs

    # frames.csv has empty frames. points.csv can fill in the end
    timestamps = {}
    points_csv = session / 'points.csv'
    if points_csv.is_file():
        with points_csv.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                try:
                    timestamps.setdefault(int(row['frame_num']), int(row['host_monotonic_ns']))
                except (TypeError, ValueError):
                    continue
    with (session / 'frames.csv').open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            try:
                timestamps[int(row['frame_num'])] = int(row['host_monotonic_ns'])
            except (TypeError, ValueError):
                continue

    invalid = 0
    for packet in packets_from_file(session / 'frames.bin'):
        try:
            frame, _, _, _, points = decode_frame(packet)
        except ValueError:
            invalid += 1
            continue
        if frame in timestamps:
            try:
                targets, _, _ = parse_ti_target_tlvs(packet)
                ti = dict(ti_targets=[target.as_dict() for target in targets])
            except ValueError as exc:
                ti = dict(ti_targets=[], ti_error=str(exc))
            yield timestamps[frame], 'radar', (frame, points, invalid, ti)


def imu_samples(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            try:
                ts = int(row['host_monotonic_ns'])
                quat = [float(row[f'quat_{axis}']) for axis in ('i', 'j', 'k', 'real')]
                gyro = [float(row[f'gyro_{axis}_rad_s']) for axis in 'xyz']
                accel = [float(row[f'accel_{axis}_m_s2']) for axis in 'xyz']
            except (TypeError, ValueError):
                continue
            if all(map(math.isfinite, quat + gyro + accel)):
                yield ts, 'imu', (quat, gyro, accel)


def tracking_args(recorded, app):
    parser = argparse.ArgumentParser(add_help=False)
    app.add_tracking_arguments(parser)
    parser.add_argument('--assume-stationary', action='store_true')
    for name in ('compensation_mode', 'comp_lookahead_frames', 'comp_window_frames',
                 'strict_tracking', 'min_object_range_m', 'alert_lateral_m', 'alert_moving_votes',
                 'assume_stationary', 'confirm_trajectory_motion', 'no_kalman_guided_recovery',
                 'no_tentative_guided_recovery'):
        if name in recorded:
            parser.set_defaults(**{name: recorded[name]})
    if 'clustering_input' in recorded:
        parser.set_defaults(cluster_input=recorded['clustering_input'])
    if 'moving_point_speed_threshold_override' in recorded:
        parser.set_defaults(mover_threshold=recorded['moving_point_speed_threshold_override'])
    return parser.parse_args([])


def play_live(session, speed, recorded):
    from src import pi_radar_imu_tracking as app

    radar = radar_frames(session)
    first_radar = next(radar, None)
    if first_radar is None:
        raise ValueError(f'{session.name} has no replayable radar frames')
    imu_path = session / 'imu.csv'
    imu = imu_samples(imu_path) if imu_path.is_file() else ()
    # feed both sensors back to the live tracker in timestamp order
    events = heapq.merge(imu, chain((first_radar,), radar), key=lambda event: event[0])
    first = next(events)

    shared = app.SharedState()
    shared.update(ti_targets=[], object_tracking=None, recording_enabled=False,
                  imu_status='initializing' if imu_path.is_file() else 'disabled',
                  imu_samples=0, last_imu_quat=None)
    stop = threading.Event()
    capture_time = first[0] / 1e9
    dispatched = time.monotonic()

    def processing_clock():
        # original capture time plus how long this run took to process
        return capture_time + (time.monotonic() - dispatched)

    live = app.build_tracker(tracking_args(recorded, app), shared,
                             clock=processing_clock)
    worker = threading.Thread(target=live.run, args=(stop,), daemon=True)
    timeline = LiveReplayTimeline()
    print(f'Processing {session.name} for live replay…', flush=True)
    worker.start()
    try:
        origin = first[0] / 1e9
        samples = gaps = 0
        previous_frame = None
        for ns, kind, values in chain((first,), events):
            event_time = ns / 1e9
            elapsed = event_time - origin
            # replay the watchdog timeout if this gap is long enough
            if live.alert.last_t is not None:
                stale_at = live.alert.last_t + live.alert.cfg.stale_timeout_s + 0.000001
                if stale_at <= event_time:
                    previous_decision = live.alert.latest
                    live.watchdog(stale_at)
                    if live.alert.latest is not previous_decision:
                        timeline.watchdog.append(dict(t=stale_at - origin, decision=live.alert.latest))
            if kind == 'imu':
                quat, gyro, accel = values
                live.imu_sample(ns, quat, gyro, accel)
                samples += 1
                shared.update(imu_status='reading', imu_samples=samples,
                              last_imu_quat=[round(v, 4) for v in quat],
                              imu_last_monotonic_ns=ns)
            else:
                frame, points, invalid, ti = values
                if previous_frame is not None:
                    gaps += max(0, frame - previous_frame - 1)
                previous_frame = frame
                shared.frame(frame, points, invalid, gaps)
                shared.update(**ti)
                capture_time, dispatched = event_time, time.monotonic()
                live.radar_frame(ns, frame, points)
                # wait here so this frame doesn't see the next IMU sample
                live.q.join()
                if live.status != 'running':
                    raise ValueError(f'Live tracker: {live.status}')
                snapshot = shared.snapshot()
                timeline.capture(elapsed, snapshot)
                if snapshot['total_frames'] % 500 == 0:
                    print(f"  processed {snapshot['total_frames']} radar frames", flush=True)
    finally:
        stop.set()
        worker.join()

    shared.update(running=False)
    payload = dict(name=session.name, speed=speed, alert_zone=live.alert.cfg.dashboard_zone(),
                   frames=timeline.frames, watchdog=timeline.watchdog, duration=elapsed,
                   final=timeline.display_state(shared.snapshot()))
    html = app.tracking_panel.build_live_dashboard(replay_data=payload)
    out = ROOT / 'replays'
    out.mkdir(parents=True, exist_ok=True)
    destination = out / f'{session.name}_live.html'
    with tempfile.TemporaryDirectory(dir=out) as directory:
        temporary = Path(directory) / destination.name
        temporary.write_text(html, encoding='utf-8')
        temporary.replace(destination)
    print(f'Wrote {destination} ({len(timeline.frames)} frames)', flush=True)
    open_dashboard(destination)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True, help='Recording folder name under sessions/')
    parser.add_argument('--view', required=True, choices=('live', 'pipeline'))
    parser.add_argument('--speed', type=float, default=1.0, help='Playback multiplier (default: 1)')
    args = parser.parse_args(argv)
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('--speed must be a finite positive number')
    sessions = ROOT / 'sessions'
    session = (sessions / args.session).resolve()
    if session.parent != sessions.resolve() or not session.is_dir():
        parser.error(f'No recording folder named {args.session!r} inside {sessions}')
    try:
        metadata = session / 'metadata.json'
        recorded = json.loads(metadata.read_text(encoding='utf-8')) if metadata.is_file() else {}
        if args.view == 'live':
            return play_live(session, args.speed, recorded)
        from src.replay_pipeline.export import main as play_pipeline

        out = ROOT / 'replays'
        options = ['--folder', str(session), '--out', str(out),
                   '--cache-dir', str(out / '_cache' / session.name),
                   '--speed', str(args.speed), '--open']
        for name, flag in (
            ('min_object_range_m', '--min-object-range-m'),
            ('clustering_input', '--cluster-input'),
            ('comp_lookahead_frames', '--lookahead'),
            ('comp_window_frames', '--window'),
            ('moving_point_speed_threshold_override', '--mover-threshold'),
        ):
            if recorded.get(name) is not None:
                options.extend((flag, str(recorded[name])))
        if recorded.get('compensation_mode') in ('cached-lag', 'offline-window'):
            options.extend(('--mode', recorded['compensation_mode']))
        for name in ('strict_tracking', 'confirm_trajectory_motion', 'no_kalman_guided_recovery',
                     'no_tentative_guided_recovery'):
            if recorded.get(name):
                options.append('--' + name.replace('_', '-'))
        return play_pipeline(options)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
