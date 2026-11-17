"""Replay a previously recorded Pi session (no radar, IMU or I2C hardware needed).

Usage:
  python replay_object_tracking.py sessions/doppler_test06 --out-dir sessions/doppler_test06/tracking_replay

Uses frames.bin + frames.csv + imu.csv + live_ego.csv. Frame timestamps and
live ego estimates are HOST time / causal estimates, not hardware sync.
This is an engineering evaluation utility, not measured classification accuracy.
"""
from __future__ import annotations
import argparse
import bisect
import csv
import json
import math
from collections import Counter
from pathlib import Path
import struct

from object_tracker import WorldObjectTracker, TrackerSettings
from alert_logic import AlertDecisionEngine, AlertSettings
from ti_target_decode import MAGIC, HEADER, TLV, parse_ti_target_tlvs

POINTSCALE = struct.Struct('<5f')
POINT = struct.Struct('<bbhHH')


def packets_from_file(path):
    with open(path, 'rb') as f:
        while True:
            header_bytes = f.read(HEADER.size)
            if not header_bytes:
                return
            if len(header_bytes) != HEADER.size or header_bytes[:8] != MAGIC:
                raise ValueError('invalid frame magic/header in binary capture')
            h = HEADER.unpack(header_bytes)
            length = h[2]
            if length < HEADER.size or length > 256_000:
                raise ValueError('invalid frame size')
            payload = f.read(length - HEADER.size)
            if len(payload) != length - HEADER.size:
                raise ValueError('truncated binary frame')
            yield header_bytes + payload


def decode_points(packet):
    """The same TLV 1020 compressed spherical format as the original logger."""
    h = HEADER.unpack_from(packet)
    off = HEADER.size
    points = []
    for _ in range(h[7]):
        kind, size = TLV.unpack_from(packet, off)
        off += TLV.size
        if kind == 1020:
            if size < 20 or (size - 20) % 8:
                raise ValueError('invalid compressed point cloud')
            se, sa, sd, sr, ss = POINTSCALE.unpack_from(packet, off)
            for i in range(off+20, off+size, POINT.size):
                e, a, d, r, snr = POINT.unpack_from(packet, i)
                er = e * se; ar = a * sa; rm = r * sr
                points.append((rm*math.cos(er)*math.sin(ar),
                               rm*math.cos(er)*math.cos(ar), rm*math.sin(er),
                               d*sd, snr*ss))
        off += size
    return points


def csv_by_frame(path):
    with open(path, newline='') as f:
        return {int(r['frame_num']): r for r in csv.DictReader(f)}


class IMUIndex:
    def __init__(self, path):
        self.times = []
        self.quats = []
        if not path.is_file():
            return
        with path.open(newline='') as f:
            for row in csv.DictReader(f):
                try:
                    q = tuple(float(row[k]) for k in ('quat_i','quat_j','quat_k','quat_real'))
                    if not 0.9 <= sum(x*x for x in q) <= 1.1:
                        continue
                    self.times.append(int(row['host_monotonic_ns']) / 1e9)
                    self.quats.append(q)
                except (ValueError, KeyError):
                    continue

    def nearest(self, t, max_delta=0.12):
        if not self.times:
            return None
        i = bisect.bisect_left(self.times, t)
        nearest = min([j for j in (i-1, i) if 0 <= j < len(self.times)],
                      key=lambda j: abs(self.times[j] - t))
        return self.quats[nearest] if abs(self.times[nearest]-t) <= max_delta else None


def replay(session: Path, output: Path, first_frames: int = 0,
           assume_stationary: bool = False, settings: TrackerSettings | None = None):
    frames = csv_by_frame(session/'frames.csv')
    ego = csv_by_frame(session/'live_ego.csv') if (session/'live_ego.csv').is_file() else {}
    imu = IMUIndex(session/'imu.csv')
    tr = WorldObjectTracker(settings, assume_stationary=assume_stationary)
    alerts = AlertDecisionEngine(AlertSettings(min_pooled_points=12, min_current_points=12,
        min_recent_strong_observations=4) if settings is not None and settings.require_doppler_for_motion
        else AlertSettings())
    output.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    source_counts = Counter()
    unique_tracks = set()
    moving_ids = set()
    ti_ids = set()
    with (output/'object_tracks_replay.csv').open('w', newline='') as out, \
         (output/'ti_targets_replay.csv').open('w', newline='') as ti_out, \
         (output/'alert_decisions_replay.csv').open('w', newline='') as alert_out:
        w = csv.writer(out)
        tw = csv.writer(ti_out)
        aw = csv.writer(alert_out)
        aw.writerow(['frame_num','host_monotonic_s','object_detected','alert_active',
                     'alert_triggered','event','state','reason','moving_track_ids'])
        w.writerow(['frame_num','object_id','status','confirmed','distance_m',
                    'lateral_m','forward_m','speed_m_s','radial_m_s','hits',
                    'ego_source','imu_pose_available','cluster_points'])
        tw.writerow(['frame_num','ti_id','x_m','y_m','z_m','vx_m_s','vy_m_s','vz_m_s',
                     'confidence','height_max_m','height_min_m'])
        for packet in packets_from_file(session/'frames.bin'):
            fnum = HEADER.unpack_from(packet)[4]
            if fnum not in frames:
                stats['frames_without_time'] += 1
                continue
            frame = frames[fnum]
            t = int(frame['host_monotonic_ns']) / 1e9
            obs = decode_points(packet)
            ti, _, _ = parse_ti_target_tlvs(packet)
            if ti:
                stats['frames_with_ti_tracks'] += 1
            for target in ti:
                ti_ids.add(target.tid)
                tw.writerow([fnum,target.tid,target.x,target.y,target.z,
                             target.vx,target.vy,target.vz,target.confidence,
                             target.height_max,target.height_min])
                stats['ti_target_rows'] += 1
            erow = ego.get(fnum)
            src = erow['source'] if erow else 'none'
            vel = ([float(erow[k]) for k in ('vx_m_s','vy_m_s','vz_m_s')]
                   if erow else None)
            quat = imu.nearest(t)
            result = tr.update(t, fnum, obs, quat=quat, ego_velocity=vel, ego_source=src)
            decision = alerts.update(t, fnum, result, imu_pose_available=quat is not None)
            aw.writerow([fnum, t, int(decision['object_detected']),
                         int(decision['alert_active']), int(decision['alert_triggered']),
                         decision['event'] or '', decision['state'], decision['reason'],
                         ';'.join(map(str, decision['moving_track_ids']))])
            stats['frames_with_object_detected'] += int(decision['object_detected'])
            stats['frames_with_alert_active'] += int(decision['alert_active'])
            stats['frames_unverified'] += int(decision['state'] == 'UNVERIFIED')
            stats['alert_on_events'] += int(decision['alert_triggered'])
            source_counts[src] += 1
            stats['frames'] += 1
            stats['points'] += len(obs)
            if quat is not None:
                stats['frames_with_imu_pose'] += 1
            if result['moving_count'] > 0:
                stats['frames_with_moving_cluster'] += 1
            if result['object_count'] > 0:
                stats['frames_with_object_cluster'] += 1
            for track in result['tracks']:
                unique_tracks.add(track['id'])
                if track['status'] == 'moving':
                    moving_ids.add(track['id'])
                w.writerow([fnum,track['id'],track['status'],track['confirmed'],
                            track['distance_m'],track['lateral_m'],track['forward_m'],
                            track['speed_m_s'],track['radial_m_s'],track['hits'],src,
                            quat is not None,track['points']])
            if first_frames and stats['frames'] >= first_frames:
                break
    summary = dict(session=str(session), frames=stats['frames'], points=stats['points'],
                   frames_with_imu_pose=stats['frames_with_imu_pose'],
                   ego_source_frames=dict(source_counts),
                   frames_with_ti_tracks=stats['frames_with_ti_tracks'],
                   ti_target_rows=stats['ti_target_rows'],ti_unique_ids=len(ti_ids),
                   frames_with_object_cluster=stats['frames_with_object_cluster'],
                   frames_with_moving_cluster=stats['frames_with_moving_cluster'],
                   custom_unique_ids=len(unique_tracks),custom_moving_unique_ids=len(moving_ids),
                   frames_with_object_detected=stats['frames_with_object_detected'],
                   frames_with_alert_active=stats['frames_with_alert_active'],
                   frames_unverified=stats['frames_unverified'],
                   alert_on_events=stats['alert_on_events'],
                   alert_policy_settings=vars(alerts.cfg),
                   settings=vars(tr.cfg), assume_stationary=assume_stationary,
                   note=('No ground truth; counts do NOT measure accuracy or false-positive rate. '
                         'Moving labels are experimental and depend on ego/IMU calibration.'))
    (output/'tracking_summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--first-frames', type=int, default=0,
                        help='0 = full session; e.g., 400 for quick smoke test')
    parser.add_argument('--strict-tracking', action='store_true',
                        help='Use same conservative lab preset as live --strict-tracking')
    parser.add_argument('--assume-stationary', action='store_true',
                        help='ONLY if radar was completely stationary throughout the clip')
    args = parser.parse_args()
    dest = args.out_dir or (args.session/'tracking_replay')
    print(json.dumps(replay(args.session, dest, args.first_frames,
                            assume_stationary=args.assume_stationary,
                            settings=TrackerSettings.strict_lab() if args.strict_tracking else None), indent=2))

if __name__ == '__main__':
    main()
