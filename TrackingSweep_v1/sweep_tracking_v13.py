#!/usr/bin/env python3
"""Sweep *actual* v13 Python tracker and alert thresholds on prerecorded radar/IMU sessions.

Run from the HooLetTheDogsOut repository. Needs existing object_tracker.py,
alert_logic.py, postcomp_filter.py, offline_window_compensation.py and
original test_compensate/compensate.py. No firmware or runtime files are edited.

Outputs are offline REPLAY diagnostics, not measured real-time latency or
validated dog-detection accuracy. See README_TRACKING_SWEEP.md.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import fields
from collections import deque, defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# Add repository root. Files remain importable from a subdirectory.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from object_tracker import TrackerSettings, WorldObjectTracker  # noqa: E402
from alert_logic import AlertSettings, AlertDecisionEngine  # noqa: E402
from postcomp_filter import extract_movers  # noqa: E402
from offline_window_compensation import OfflineWindowCompensator  # noqa: E402

SCRIPT_VERSION = 'v1.0'
MOVING_CASES = {
    2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 15, 16,
    18, 20, 21, 23, 24, 26, 28, 29, 31, 32,
    34, 35, 36, 37, 39, 40, 42, 43, 44, 45, 47, 48,
}
STILL_CASES = {1, 6, 9, 14, 17, 22, 25, 30, 33, 38, 41, 46}
OCCLUDED_CASES = set(range(49, 61))
TWO_PERSON_CASES = {6, 7, 8, 14, 15, 16, 22, 23, 24, 30, 31, 32, 38, 39, 40, 46, 47, 48}
STATIONARY_RADAR_CASES = set(range(1, 17)) | set(range(33, 41)) | {49, 50, 51, 55, 56, 57}
EXCLUDED_RANGE_CASES = {3, 11, 35, 43}  # 2m lateral cases, if min_range=3.5m
VALID_TRIALS = set(range(1, 61)) - {19, 27}

DEFAULT_GRID = {
    'gate_m': [0.8, 1.0],
    'reacquire_max_gap_s': [0.30, 0.45],
    'lost_timeout_s': [0.8, 1.1],
    'support_window_s': [0.48, 0.65],
}
PRESET_GRIDS = {
    'continuity': DEFAULT_GRID,
    'small': {'gate_m': [0.8, 1.0], 'reacquire_max_gap_s': [0.30, 0.45]},
    'sensitivity': {'min_strong_observations': [2, 3],
                    'birth_min_current_points': [2, 3, 4],
                    'hybrid_min_mover_points': [2, 3]},
}


def parse_ids(text: str) -> list[int]:
    ids = []
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            ids.extend(range(int(a), int(b) + 1))
        else:
            ids.append(int(part))
    ids = list(dict.fromkeys(ids))
    invalid = set(ids) - VALID_TRIALS
    if invalid:
        raise ValueError(f'Unknown/missing trial IDs: {sorted(invalid)} (19,27 are not listed)')
    if not ids:
        raise ValueError('No trial IDs selected')
    return ids


def load_trial_map(path: Path | None) -> dict[int, Path]:
    mapping = {}
    if path is None:
        return mapping
    with path.open(newline='', encoding='utf-8-sig') as handle:
        rows = csv.DictReader(handle)
        if 'trial_id' not in (rows.fieldnames or []) or 'path' not in rows.fieldnames:
            raise ValueError('Trial map CSV requires trial_id,path columns')
        for r in rows:
            p = Path(r['path'].strip())
            if not p.is_absolute():
                p = (path.parent / p).resolve()
            mapping[int(r['trial_id'])] = p
    return mapping


def resolve_trials(data_root: Path, ids: list[int], mapping: dict[int, Path]):
    """Discover sessions under arbitrary nested campaign_data directory layouts."""
    folders = sorted({p.parent.resolve() for p in data_root.rglob('points.csv')}) if data_root.exists() else []
    result = {}
    for tid in ids:
        if tid in mapping:
            folder = mapping[tid].resolve()
        else:
            candidates = []
            # Requires an ID token in the folder name, not an unrelated timestamp.
            pat = re.compile(r'(?i)(?:^|[^a-z0-9])(?:trial|test|case|run|t)?[_\- ]*0*' +
                             str(tid) + r'(?:[^0-9]|$)')
            for folder in folders:
                if pat.search(folder.name):
                    candidates.append(folder)
            if len(candidates) != 1:
                hint = ('No match' if not candidates else 'Multiple matches: ' + ', '.join(map(str, candidates[:6])))
                raise ValueError(f'Trial {tid}: {hint}. Provide --map trial_map.csv with trial_id,path.')
            folder = candidates[0]
        if not (folder / 'points.csv').is_file():
            raise FileNotFoundError(f'Trial {tid}: missing {folder / "points.csv"}')
        result[tid] = folder
    return result


def norm_quat(q):
    q = np.asarray(q, float)
    if q.shape == (4,) and np.isfinite(q).all() and .9 <= np.linalg.norm(q) <= 1.1:
        return (q / np.linalg.norm(q)).tolist()
    return None


def read_imu(folder: Path):
    path = folder / 'imu.csv'
    if not path.exists():
        return []
    out = []
    with path.open(newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            try:
                t = int(r['host_monotonic_ns']) / 1e9
                q = norm_quat([float(r[k]) for k in ('quat_i','quat_j','quat_k','quat_real')])
                if q is None:
                    continue
                gyro = [float(r[k]) for k in ('gyro_x_rad_s','gyro_y_rad_s','gyro_z_rad_s')]
                acc = [float(r[k]) for k in ('accel_x_m_s2','accel_y_m_s2','accel_z_m_s2')]
                if not all(math.isfinite(v) for v in gyro + acc):
                    continue
                out.append((t, q, gyro, acc))
            except (KeyError, ValueError, TypeError):
                continue
    out.sort(key=lambda v: v[0])
    return out


def read_frames(folder: Path, max_frames=0):
    """Read same-frame (XYZ,doppler,SNR) points; preserve point_index ordering.

    Prefer frames.csv because otherwise zero-point frames are lost. Original
    capture timestamps are essential for IMU alignment.
    """
    point_rows = defaultdict(list)
    times = {}
    with (folder / 'points.csv').open(newline='', encoding='utf-8-sig') as f:
        r = csv.DictReader(f)
        mandatory = {'frame_num','point_index','x_m','y_m','z_m','doppler_m_s','snr_ti_units','host_monotonic_ns'}
        if not mandatory.issubset(r.fieldnames or []):
            raise ValueError(f'{folder}/points.csv missing columns {mandatory - set(r.fieldnames or [])}')
        for row in r:
            try:
                fn = int(row['frame_num'])
                pi = int(row['point_index'])
                nums = [float(row[k]) for k in ('x_m','y_m','z_m','doppler_m_s','snr_ti_units')]
                t = int(row['host_monotonic_ns']) / 1e9
                if not all(math.isfinite(v) for v in nums):
                    continue
                point_rows[fn].append((pi, nums))
                times[fn] = t
            except (ValueError, KeyError):
                continue
    fp = folder / 'frames.csv'
    if fp.exists():
        with fp.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                try:
                    times[int(row['frame_num'])] = int(row['host_monotonic_ns']) / 1e9
                except (ValueError, KeyError):
                    pass
    frames = []
    for n, (fn, t) in enumerate(sorted(times.items())):
        if max_frames and n >= max_frames:
            break
        arr = point_rows.get(fn, [])
        arr.sort(key=lambda x: x[0])
        # Preserve exact raw frame indices; validation prevents silent mismatch.
        indices = [k for k, _ in arr]
        if indices and indices != list(range(len(indices))):
            raise ValueError(f'{folder} frame {fn}: point_index must be consecutive from 0; got {indices[:6]}')
        frames.append((t, fn, [p for _, p in arr]))
    if not frames:
        raise ValueError(f'{folder}: no radar frames found')
    return frames


def pose_at(imu, ts, max_age=.12):
    if not imu:
        return None
    # Binary search in monotonic-ordered samples; no extrapolation beyond 120 ms.
    from bisect import bisect_left
    times = [s[0] for s in imu] if not isinstance(imu, IMUBuffer) else imu.ts
    k = bisect_left(times, ts)
    if k == 0:
        return imu[0][1] if abs(times[0]-ts) <= max_age else None
    if k >= len(times):
        return imu[-1][1] if abs(times[-1]-ts) <= max_age else None
    t0, t1 = times[k-1], times[k]
    if t1-t0 < .15 and max(ts-t0,t1-ts) <= .15:
        qa, qb = imu[k-1][1], imu[k][1]
        try:
            return Slerp([t0,t1], Rotation.from_quat([qa,qb]))([ts]).as_quat()[0].tolist()
        except ValueError:
            pass
    nearest = imu[k-1] if ts-t0 <= t1-ts else imu[k]
    return nearest[1] if abs(nearest[0]-ts) <= max_age else None


class IMUBuffer(list):
    def __init__(self, rows):
        super().__init__(rows)
        self.ts = [r[0] for r in rows]


def json_atomic(path: Path, content: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmpname = tempfile.mkstemp(prefix='.partial_', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(content, f, separators=(',', ':'), allow_nan=False)
        os.replace(tmpname, path)
    finally:
        if os.path.exists(tmpname):
            os.unlink(tmpname)


def source_signature(folder: Path, mode, lookahead, window, max_frames):
    files = [folder / 'points.csv', folder / 'frames.csv', folder / 'imu.csv',
             REPO / 'offline_window_compensation.py', REPO / 'test_compensate' / 'compensate.py']
    signatures = []
    for p in files:
        if p.exists():
            st = p.stat()
            signatures.append([str(p.resolve()),st.st_size,st.st_mtime_ns])
    return hashlib.sha256(json.dumps([SCRIPT_VERSION,mode,lookahead,window,max_frames,signatures]).encode()).hexdigest()


def build_cache(tid: int, folder: Path, cache_dir: Path, *, mode, lookahead, window, max_frames,
                force=False):
    if mode == 'stationary-reference' and tid not in STATIONARY_RADAR_CASES:
        raise ValueError(f'Trial {tid} has a moving radar; stationary-reference would fabricate target motion')
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f'trial_{tid:02d}_{mode}.json'
    sig = source_signature(folder, mode, lookahead, window, max_frames)
    if not force and path.exists():
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            if data.get('source_signature') == sig:
                print(f'  cache HIT trial {tid}: {len(data["frames"])} processed frames', flush=True)
                return data
        except (ValueError, KeyError):
            pass
    frames = read_frames(folder, max_frames)
    imu = IMUBuffer(read_imu(folder))
    if mode != 'stationary-reference' and len(imu) < 3:
        raise ValueError(f'Trial {tid}: no usable IMU samples (requires imu.csv for {mode})')
    print(f'  compensating trial {tid}: {len(frames)} frames, {len(imu)} IMU samples', flush=True)
    C = None
    compensator = None
    if mode in ('cached-lag','offline-window'):
        compensator = OfflineWindowCompensator(lookahead_frames=lookahead,
                    window_frames=window, cached=(mode == 'cached-lag'))
        C = compensator.C
    t_offset = float(C.TIME_OFFSET_S) if C is not None else 0.
    processed = []
    win = deque(maxlen=window)
    # Only IMU samples available at current incoming radar frame are exposed,
    # corresponding to the online asynchronous processing contract.
    i = 0
    for t, fn, raw in frames:
        if mode == 'stationary-reference':
            entry = {'src':'still','v':[0.,0.,0.],
                     'comp':[[p[0],p[1],p[3],0] for p in raw if np.isfinite(p).all() and np.linalg.norm(p[:3])>.1],
                     'sigma_max_m_s':0.}
            target = (t,fn,raw)
            samples = []
        else:
            win.append((t,fn,raw))
            if len(win) < window:
                continue
            while i < len(imu) and imu[i][0] <= t:
                i += 1
            # Match the live worker's bounded 450-sample IMU history.
            samples = imu[max(0,i-450):i]
            outcome = compensator.compensate(win, samples)
            if outcome is None:
                continue
            target, entry, _stats = outcome
        tt, fnum, raw_target = target
        if mode == 'stationary-reference':
            quat = [0.,0.,0.,1.]
        else:
            # Live orientation lookup sees only recently received IMU samples.
            quat = pose_at(IMUBuffer(imu[max(0,i-100):i]), tt+t_offset)
        src = entry.get('src','none')
        vel = entry.get('v')
        sigma = entry.get('sigma_max_m_s', 0.)
        processed.append({'t':tt,'fnum':fnum,'raw':raw_target,'src':src,
                          'velocity':vel,'comp':entry.get('comp',[]),
                          'quat':quat,'sigma':sigma})
        if len(processed) % 120 == 0:
            print(f'    ... {len(processed)} compensated target frames', flush=True)
    data = {'format':'tracking_sweep_compensation_cache_v1', 'trial_id':tid,
            'source_signature':sig, 'source_folder':str(folder), 'mode':mode,
            'frames':processed, 'recording_start_t':frames[0][0], 'total_source_frames':len(frames),
            'imu_samples':len(imu)}
    json_atomic(path, data)
    return data


def get_grid(args):
    if args.grid_file:
        grid = json.loads(args.grid_file.read_text(encoding='utf-8'))
    else:
        grid = PRESET_GRIDS[args.preset]
    if not isinstance(grid, dict) or not grid:
        raise ValueError('Grid must be nonempty JSON object mapping setting names to arrays of values')
    tracker_fields = {f.name for f in fields(TrackerSettings)}
    valid = tracker_fields | {'mover_threshold_m_s'}
    invalid = set(grid) - valid
    if invalid:
        raise ValueError(f'Unknown sweep settings: {sorted(invalid)}. Valid tracker settings: {sorted(tracker_fields)}')
    keys = list(grid)
    values = []
    for key in keys:
        v = grid[key]
        if not isinstance(v, list) or not v:
            raise ValueError(f'{key}: expected nonempty JSON list')
        values.append(v)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*values)]
    # Always include baseline once, even if grid doesn't.
    combos.insert(0, {})
    unique = []
    seen = set()
    for combo in combos:
        s = json.dumps(combo,sort_keys=True)
        if s not in seen:
            unique.append(combo);seen.add(s)
    if len(unique) > args.max_combinations:
        raise ValueError(f'Grid generates {len(unique)} configurations > --max-combinations {args.max_combinations}. Narrow --grid-file or increase the limit.')
    return unique


def trial_role(tid, min_range):
    if tid in OCCLUDED_CASES:
        return 'unknown_occlusion'
    if min_range > 2.0 and tid in EXCLUDED_RANGE_CASES:
        return 'ignored_near_range'
    if tid in MOVING_CASES:
        return 'positive_moving'
    if tid in STILL_CASES:
        return 'negative_stationary'
    return 'unknown'


def read_labels(path):
    """Optional timestamp-region truth; moving 0/1, x/y/radius may be blank."""
    if not path:
        return {}
    result = defaultdict(list)
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        needed = {'trial_id','start_s','end_s','expected_moving'}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError('labels CSV needs trial_id,start_s,end_s,expected_moving')
        for r in reader:
            def n(k):
                return float(r[k]) if r.get(k,'').strip() else None
            expected = r['expected_moving'].strip().lower()
            if expected not in ('0','1','unknown'):
                raise ValueError('expected_moving must be 0, 1, or unknown')
            result[int(r['trial_id'])].append({'a':float(r['start_s']),'b':float(r['end_s']),
                                                'moving': None if expected=='unknown' else bool(int(expected)),
                                                'x':n('x_m'),'y':n('y_m'),'radius':n('radius_m')})
    return result


def frame_truth(annotations, tid, t_rel, default_role):
    rows = [r for r in annotations.get(tid,[]) if r['a'] <= t_rel <= r['b']]
    if rows:
        # A frame can contain multiple targets; first match is sufficient for
        # the narrow single-target spatial annotation feature.
        return rows[0]
    if annotations and tid in annotations:
        return {'moving':None,'x':None,'y':None,'radius':None}
    expected = {'positive_moving':True,'negative_stationary':False}.get(default_role)
    return {'moving':expected,'x':None,'y':None,'radius':None}


def is_match(track, truth):
    if truth['x'] is None or truth['y'] is None or truth['radius'] is None:
        return True
    # Relative radar coordinates; valid only when labels use the same local frame.
    return ((float(track['lateral_m'])-truth['x'])**2 +
            (float(track['forward_m'])-truth['y'])**2) <= truth['radius']**2


def replay_trial(tid, cache, params, args, annotations):
    cfg = TrackerSettings.compensated_movers(strict=args.strict_tracking)
    for key, value in params.items():
        if key == 'mover_threshold_m_s':
            continue
        setattr(cfg,key,value)
    cfg.min_range_m = args.min_object_range_m
    cfg.require_motion_displacement = args.confirm_trajectory_motion
    tracker = WorldObjectTracker(cfg, assume_stationary=(args.mode == 'stationary-reference'))
    alert_cfg = AlertSettings(min_range_m=args.min_object_range_m,
                              min_pooled_points=4,min_current_points=3,
                              min_supporting_frames=2,min_recent_strong_observations=3)
    alerts = AlertDecisionEngine(alert_cfg)
    threshold = float(params.get('mover_threshold_m_s', args.mover_threshold))
    available = {'radar','still','interp'} if args.mode in ('cached-lag','offline-window') else {'still'}
    data = cache['frames']
    if not data:
        raise ValueError(f'Trial {tid}: no frames processed in compensation stage')
    role = trial_role(tid,args.min_object_range_m)
    total = 0
    positive = negative = 0
    visible_positive = moving_positive = 0
    false_moving_negative = 0
    false_alert_negative = 0
    alert_on_positive = 0
    all_ons = 0
    quality_frames = 0
    blink_events = 0
    blank_run = max_blank_run = 0
    prev_visible = False
    confirmed_track_ids = set()
    trace = []
    frame_times = []
    excess_track_frames = 0
    pooled_matches_total = recovery_matches_total = 0
    unmatched_total = gated_pairs_total = 0
    internally_confirmed_but_blank = 0
    t_start = float(cache.get('recording_start_t', data[0]['t']))
    for frame in data:
        t, fn, raw = frame['t'], frame['fnum'], frame['raw']
        truth = frame_truth(annotations,tid,t-t_start,role)
        expect = truth['moving']
        src = frame['src']
        sigma = frame.get('sigma')
        trusted = src in available and frame['quat'] is not None and frame['velocity'] is not None
        if args.mode != 'stationary-reference':
            try:
                trusted = trusted and math.isfinite(float(sigma)) and float(sigma) <= 0.50
            except (ValueError,TypeError):
                trusted = False
        entry = {'comp':frame['comp'],'src':src}
        movers = extract_movers(raw,entry,threshold_m_s=threshold,
                    trusted_sources=available if trusted else ())
        trusted = bool(movers.trusted and trusted)
        if args.cluster_input == 'hybrid' and trusted:
            spatial = [(r['x_m'],r['y_m'],r['z_m'],r['doppler_comp_m_s'],raw[r['point_index']][4])
                       for r in movers.records]
            indices = [r['point_index'] for r in movers.records]
        elif args.cluster_input == 'hybrid':
            spatial, indices = [], []
        else:
            spatial, indices = movers.points,movers.indices
        result = tracker.update(t, fn, spatial,
                    quat=frame['quat'], ego_velocity=frame['velocity'],
                    ego_source=src if trusted else 'none',
                    point_indices=indices,doppler_already_compensated=True,
                    motion_seed_indices=movers.indices if args.cluster_input=='hybrid' else None,
                    motion_gate_birth=args.cluster_input=='hybrid')
        diag = result.get('assignment_diagnostics', {})
        pooled_matches_total += int(diag.get('pooled_matches',0))
        recovery_matches_total += int(diag.get('recovery_matches',0))
        unmatched_total += int(diag.get('unmatched_existing_tracks',0))
        gated_pairs_total += int(diag.get('gated_pairs',0))
        decision = alerts.update(t,fn,result,
                imu_pose_available=frame['quat'] is not None,
                capture_to_process_s=0.0)  # Algorithmic replay only, NOT physical latency.
        confirmed = [tr for tr in result['tracks'] if tr['confirmed'] and
                     tr.get('current_point_indices') and tr['status'] in ('object','moving') and
                     tr['distance_m'] >= args.min_object_range_m]
        moving = [tr for tr in confirmed if tr['status']=='moving']
        matching = [tr for tr in confirmed if is_match(tr,truth)]
        matching_moving = [tr for tr in moving if is_match(tr,truth)]
        visible = bool(matching)
        internally_confirmed_but_blank += int(not confirmed and any(tr['confirmed'] for tr in result['tracks']))
        moving_now = bool(matching_moving)
        for tr in matching:
            confirmed_track_ids.add(tr['id'])
        # Spatial ground truth, if available, prevents counting wall tracks as
        # a correctly detected human. No such annotation = WEAK PROXY.
        if expect is True:
            positive += 1
            visible_positive += int(visible)
            moving_positive += int(moving_now)
            alert_on_positive += int(decision['alert_triggered'])
            if not visible and prev_visible:
                blink_events += 1
            blank_run = blank_run+1 if not visible else 0
            max_blank_run = max(max_blank_run,blank_run)
            prev_visible = visible
            n_expected = 2 if tid in TWO_PERSON_CASES else 1
            excess_track_frames += max(0, len(confirmed)-n_expected)
        elif expect is False:
            negative += 1
            false_moving_negative += int(bool(moving))
            false_alert_negative += int(decision['alert_triggered'])
        else:
            prev_visible = False
        total += 1
        quality_frames += int(trusted)
        all_ons += int(decision['alert_triggered'])
        frame_times.append(t)
        if args.write_traces:
            trace.append({'frame_num':fn,'time_s':round(t-t_start,3),
                          'expected_motion':expect,'quality':src,'trusted':trusted,
                          'raw_points':len(raw),'mover_points':len(movers.points),
                          'confirmed_count':len(confirmed),'moving_count':len(moving),
                          'track_ids':[tr['id'] for tr in confirmed],
                          'visible_match':visible,'alert_on':bool(decision['alert_triggered']),
                          'pooled_matches':result.get('assignment_diagnostics',{}).get('pooled_matches'),
                          'recovery_matches':diag.get('recovery_matches'),
                          'unmatched_existing_tracks':diag.get('unmatched_existing_tracks'),
                          'gated_pairs':diag.get('gated_pairs')})
    span = max(.001, data[-1]['t']-data[0]['t'])
    median_dt = statistics.median([b-a for a,b in zip(frame_times,frame_times[1:]) if b>a]) if len(frame_times)>1 else 0.
    if expect is None and positive==0 and negative==0:
        role = 'unscored'
    metrics = {'trial_id':tid,'role':role,'frames':total,'duration_s':round(span,3),
               'trusted_frame_fraction':round(quality_frames/max(1,total),4),
               'positive_frames':positive,'negative_frames':negative,
               'confirmed_coverage':round(visible_positive/max(1,positive),4) if positive else None,
               'moving_coverage':round(moving_positive/max(1,positive),4) if positive else None,
               'blink_events':blink_events,
               'blink_per_min':round(60*blink_events/span,3),
               'longest_blank_s':round(max_blank_run*median_dt,3),
               'unique_confirmed_ids':len(confirmed_track_ids),
               'pooled_matches_total':pooled_matches_total,
               'recovery_matches_total':recovery_matches_total,
               'unmatched_existing_total':unmatched_total,
               'gated_pairs_total':gated_pairs_total,
               'confirmed_but_final_blank_frames':internally_confirmed_but_blank,
               'excess_track_fraction':round(excess_track_frames/max(1,positive),4) if positive else None,
               'negative_moving_frame_fraction':round(false_moving_negative/max(1,negative),4) if negative else None,
               'false_alerts_negative':false_alert_negative,
               'alert_events_positive':alert_on_positive,'alert_events_total':all_ons,
               'latency_measured':False,
               'has_spatial_ground_truth':any((r['x'] is not None and r['y'] is not None and r['radius'] is not None)
                                             for r in annotations.get(tid,[]))}
    return metrics, trace


def score_combo(trial_metrics):
    """Heuristic diagnostic score. Does NOT estimate accuracy or dog sensitivity."""
    pos = [m for m in trial_metrics if m['positive_frames']]
    neg = [m for m in trial_metrics if m['negative_frames']]
    coverage = statistics.mean(m['confirmed_coverage'] for m in pos) if pos else None
    moving = statistics.mean(m['moving_coverage'] for m in pos) if pos else None
    blink = statistics.mean(m['blink_per_min'] for m in pos) if pos else None
    excess = statistics.mean(m['excess_track_fraction'] for m in pos) if pos else None
    neg_moving = statistics.mean(m['negative_moving_frame_fraction'] for m in neg) if neg else None
    false_on = sum(m['false_alerts_negative'] for m in neg)
    unmatched_per_frame = sum(m['unmatched_existing_total'] for m in trial_metrics) / max(1,sum(m['frames'] for m in trial_metrics))
    recovery_per_frame = sum(m['recovery_matches_total'] for m in trial_metrics) / max(1,sum(m['frames'] for m in trial_metrics))
    neg_time = sum(m['duration_s'] for m in neg)/60
    false_on_per_min = false_on/max(.001,neg_time) if neg else None
    # Score is comparative ONLY and deliberately leaves no meaningful ranking
    # without both moving-positive and stationary-negative trials.
    score = (60*coverage + 30*moving - 0.35*blink - 8*excess -
             30*neg_moving - 10*false_on_per_min) if pos and neg else None
    return {'proxy_score':round(score,3) if score is not None else None,
            'positive_trial_count':len(pos),'negative_trial_count':len(neg),
            'mean_confirmed_coverage':round(coverage,4) if coverage is not None else None,
            'mean_moving_coverage':round(moving,4) if moving is not None else None,
            'mean_blink_per_min':round(blink,3) if blink is not None else None,
            'mean_excess_track_fraction':round(excess,4) if excess is not None else None,
            'mean_false_moving_fraction':round(neg_moving,4) if neg_moving is not None else None,
            'negative_alerts_per_min':round(false_on_per_min,3) if false_on_per_min is not None else None,
            'mean_unmatched_tracks_per_frame':round(unmatched_per_frame,3),
            'mean_recovery_matches_per_frame':round(recovery_per_frame,3)}


def save_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    keys = list(rows[0])
    with path.open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
        writer.writeheader()
        for r in rows:
            writer.writerow({k:(json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v)
                             for k,v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--trials',required=True,help='Trial IDs, e.g. 2,10,18,34,42 or 1-5')
    ap.add_argument('--data-root',type=Path,default=Path('campaign_data'))
    ap.add_argument('--map',type=Path,help='CSV containing trial_id,path if folder names differ')
    ap.add_argument('--out',type=Path,default=Path('../capstone_sweep_results'))
    ap.add_argument('--mode',choices=['cached-lag','offline-window','stationary-reference'],default='cached-lag')
    ap.add_argument('--lookahead',type=int,default=2)
    ap.add_argument('--window',type=int,default=6)
    ap.add_argument('--mover-threshold',type=float,default=0.35)
    ap.add_argument('--min-object-range-m',type=float,default=3.5)
    ap.add_argument('--cluster-input',choices=['hybrid','movers'],default='hybrid')
    ap.add_argument('--strict-tracking',action='store_true')
    ap.add_argument('--confirm-trajectory-motion',action='store_true')
    ap.add_argument('--preset',choices=sorted(PRESET_GRIDS),default='continuity')
    ap.add_argument('--grid-file',type=Path,help='JSON parameter grid; overrides --preset')
    ap.add_argument('--labels',type=Path,help='Optional CSV: trial_id,start_s,end_s,expected_moving,x_m,y_m,radius_m')
    ap.add_argument('--max-frames',type=int,default=0,help='Limit each trial for a quick smoke test')
    ap.add_argument('--max-combinations',type=int,default=120)
    ap.add_argument('--cache-only',action='store_true',help='Only calculate compensation caches')
    ap.add_argument('--force-recompute',action='store_true')
    ap.add_argument('--write-traces',action='store_true',help='Detailed frame-level CSV per trial and configuration')
    a = ap.parse_args(argv)
    ids = parse_ids(a.trials)
    paths = resolve_trials(a.data_root,ids,load_trial_map(a.map))
    a.out.mkdir(parents=True,exist_ok=True)
    print('Selected recordings:')
    for tid in ids:
        print(f'  {tid:02d}: {paths[tid]} | role={trial_role(tid,a.min_object_range_m)}')
    annotations = read_labels(a.labels)
    if a.labels is None:
        print('WARNING: no frame-level labels. Rankings are weak heuristic proxies, NOT accuracy.')
    caches = {}
    for tid in ids:
        caches[tid] = build_cache(tid,paths[tid],a.out/'cache',mode=a.mode,
                  lookahead=a.lookahead,window=a.window,max_frames=a.max_frames,
                  force=a.force_recompute)
    if a.cache_only:
        print('Compensation cache created. Run again without --cache-only to sweep.')
        return 0
    combinations = get_grid(a)
    print(f'Running {len(combinations)} configurations across {len(ids)} trials', flush=True)
    summary_rows = []
    trial_rows = []
    start = time.perf_counter()
    for ci,combo in enumerate(combinations):
        p = dict(combo)
        trial_metrics = []
        for tid in ids:
            metrics,trace = replay_trial(tid,caches[tid],p,a,annotations)
            trial_metrics.append(metrics)
            trial_rows.append({'config_id':ci,'parameters':p,**metrics})
            if a.write_traces:
                save_csv(a.out/'traces'/f'config_{ci:03d}_trial_{tid:02d}.csv', trace)
        row = {'config_id':ci,'parameters':p,**score_combo(trial_metrics)}
        summary_rows.append(row)
        if (ci+1)%5==0 or ci==0 or ci+1==len(combinations):
            print(f'  config {ci+1}/{len(combinations)} | score={row["proxy_score"]} | elapsed={time.perf_counter()-start:.1f}s',flush=True)
    ranked = sorted(summary_rows,key=lambda d:(d['proxy_score'] is not None,
                    d['proxy_score'] if d['proxy_score'] is not None else -1e9),reverse=True)
    save_csv(a.out/'ranked_configs.csv',ranked)
    save_csv(a.out/'per_trial_metrics.csv',trial_rows)
    json_atomic(a.out/'run_info.json',{'version':SCRIPT_VERSION,'trial_folders':{str(k):str(v) for k,v in paths.items()},
               'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
               'configurations':summary_rows,'explanation':
               'Scores are heuristic proxies. Alert capture latency is NOT measured; do not report as tested detection accuracy.'})
    print('\nWrote:',a.out/'ranked_configs.csv',a.out/'per_trial_metrics.csv')
    if ranked[0]['proxy_score'] is None:
        print('No numeric score: include at least one moving trial and one stationary trial, with expected-motion labels.')
    else:
        print('Top candidate (NOT validated):',json.dumps(ranked[0],indent=2))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError, RuntimeError, KeyError) as exc:
        print('ERROR:',exc,file=sys.stderr)
        sys.exit(2)
