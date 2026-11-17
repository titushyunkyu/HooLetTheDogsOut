"""Replay v7's *logged post-compensation* movement flags, never raw Doppler.

Requires points_compensated_live.csv, compensation_frames.csv, frames.csv,
live_ego.csv, imu.csv from a v7 session. Re-runs the tracker/alert offline using
exactly the saved is_mover points; assumes same causal compensation was already
completed during the original live run. It is not a timing/accuracy guarantee.
"""
from pathlib import Path
import argparse
import csv
import json
from collections import Counter, defaultdict
from object_tracker import TrackerSettings, WorldObjectTracker
from alert_logic import AlertSettings, AlertDecisionEngine
from replay_object_tracking import IMUIndex, csv_by_frame


def replay(session: Path, outdir: Path, *, strict=False, limit=0):
    status_path = session / 'compensation_frames.csv'
    points_path = session / 'points_compensated_live.csv'
    if not status_path.exists() or not points_path.exists():
        raise FileNotFoundError('This replay requires v7 compensation_frames.csv and points_compensated_live.csv')
    status = csv_by_frame(status_path)
    ego = csv_by_frame(session/'live_ego.csv')
    imu = IMUIndex(session/'imu.csv')
    all_points = defaultdict(list)
    with points_path.open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['is_mover'] in ('1', 'True', 'true'):
                all_points[int(r['frame_num'])].append(r)
    settings = TrackerSettings.compensated_movers(strict=strict)
    alerts_cfg = (AlertSettings(min_pooled_points=6, min_current_points=4, min_supporting_frames=3,
                                 min_recent_strong_observations=4) if strict else
                  AlertSettings(min_pooled_points=4, min_current_points=3, min_supporting_frames=2,
                                min_recent_strong_observations=3))
    tracker = WorldObjectTracker(settings)
    alerts = AlertDecisionEngine(alerts_cfg)
    outdir.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    unique_ids = set()
    with (outdir/'object_tracks_replay.csv').open('w', newline='') as ft, \
         (outdir/'alert_decisions_replay.csv').open('w', newline='') as fa:
        tw = csv.writer(ft); aw = csv.writer(fa)
        tw.writerow(['frame_num','track_id','status','confirmed','x_m','y_m','distance_m',
                     'radial_m_s','current_points','raw_point_indices'])
        aw.writerow(['frame_num','mover_points','object_detected','alert_active',
                     'alert_triggered','state','reason','track_ids'])
        for fnum, fr in sorted(status.items()):
            er = ego.get(fnum)
            if er is None:
                counts['frames_missing_ego'] += 1
                continue
            t = float(fr['host_monotonic_s'])
            quat = imu.nearest(t)
            reliable = fr['ego_trusted'] == '1' and quat is not None
            src = er['source'] if reliable else 'none'
            vel = [float(er[k]) for k in ('vx_m_s','vy_m_s','vz_m_s')]
            rows = all_points.get(fnum, []) if reliable else []
            points = [(float(r['x_m']),float(r['y_m']),float(r['z_m']),
                       float(r['doppler_comp_m_s']),1.) for r in rows]
            indices = [int(r['point_index']) for r in rows]
            tracks = tracker.update(t, fnum, points, quat=quat, ego_velocity=vel,
                                    ego_source=src, point_indices=indices,
                                    doppler_already_compensated=True)
            d = alerts.update(t, fnum, tracks, imu_pose_available=quat is not None)
            aw.writerow([fnum,len(points),int(d['object_detected']),int(d['alert_active']),
                         int(d['alert_triggered']),d['state'],d['reason'],
                         ';'.join(map(str,d['moving_track_ids']))])
            for tr in tracks['tracks']:
                unique_ids.add(tr['id'])
                tw.writerow([fnum,tr['id'],tr['status'],int(tr['confirmed']),
                             tr['x_m'],tr['y_m'],tr['distance_m'],tr['radial_m_s'],
                             tr['current_points'],';'.join(map(str,tr['current_point_indices']))])
            counts['frames'] += 1
            counts['mover_points'] += len(points)
            counts['alert_on_events'] += int(d['alert_triggered'])
            counts['frames_with_object'] += int(d['object_detected'])
            if limit and counts['frames']>=limit:
                break
    summary = {'frames':counts['frames'], 'filtered_mover_points':counts['mover_points'],
               'unique_track_ids':len(unique_ids), 'alert_on_events':counts['alert_on_events'],
               'frames_with_object':counts['frames_with_object'],
               'frames_missing_ego':counts['frames_missing_ego'],
               'strict':strict,'note':'Replayed stored *causal* is_mover flags. No human-labeled ground truth.'}
    (outdir/'tracking_summary.json').write_text(json.dumps(summary, indent=2))
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('session',type=Path)
    ap.add_argument('--out-dir',type=Path)
    ap.add_argument('--strict-tracking',action='store_true')
    ap.add_argument('--first-frames',type=int,default=0)
    a=ap.parse_args()
    print(json.dumps(replay(a.session, a.out_dir or a.session/'postcomp_replay',
                            strict=a.strict_tracking,limit=a.first_frames), indent=2))
