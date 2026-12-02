#!/usr/bin/env python3
"""Offline six-stage replay of the INSTALLED HooLetTheDogsOut tracker.

Creates a self-contained HTML player, no radar / Pi connection / internet needed.
Uses the same recording reader, v10 fixed-lag compensation cache, v13
WorldObjectTracker, postcomp_filter and AlertDecisionEngine as TrackingSweep_v1.
Hungarian presents ACTUAL assigned point indices; Kalman presents the estimated
state (and a computed pre-update prediction), not fictional filtered point clouds.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict, deque
from pathlib import Path
import sys
import webbrowser

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SWEEP_PATH = ROOT / 'TrackingSweep_v1'
if not (SWEEP_PATH / 'sweep_tracking_v13.py').exists():
    raise SystemExit('Missing TrackingSweep_v1/sweep_tracking_v13.py. Install CampaignSweep v1.1 first.')
for folder in (str(ROOT), str(SWEEP_PATH)):
    if folder not in sys.path:
        sys.path.insert(0, folder)

from sweep_campaign_runs import discover, choose  # noqa: E402
from sweep_tracking_v13 import build_cache, source_signature  # noqa: E402
from object_tracker import (TrackerSettings, WorldObjectTracker,
                            R_IMU_FROM_RADAR)  # noqa: E402
from postcomp_filter import extract_movers  # noqa: E402
from alert_logic import AlertSettings, AlertDecisionEngine  # noqa: E402


def finite(value, places=3):
    try:
        v = float(value)
        return round(v, places) if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def read_params(path: Path | None, config_id: int | None) -> dict:
    if path is None:
        if config_id is not None:
            raise ValueError('--config-id requires --config-file')
        return {}
    rows = list(csv.DictReader(path.open(newline='', encoding='utf-8-sig')))
    if not rows:
        raise ValueError(f'No rows in {path}')
    if config_id is None:
        raise ValueError('--config-file requires --config-id (e.g. 0 or 20)')
    picks = [r for r in rows if r.get('config_id', '') == str(config_id)]
    if len(picks) != 1:
        raise ValueError(f'Configuration ID {config_id} not uniquely present in {path}')
    out = json.loads(picks[0]['parameters'])
    if not isinstance(out, dict):
        raise ValueError('parameters column must contain JSON object')
    return out


def source_dir(args):
    if args.folder:
        folder = args.folder.resolve()
        if not (folder / 'points.csv').is_file():
            raise ValueError(f'No points.csv in {folder}')
        return folder
    if args.case is None or args.run is None:
        raise ValueError('Supply --case and --run, or --folder')
    found = discover(args.data_root.resolve())
    options = found.get((args.case, args.run), [])
    chosen = choose(options, args.variant)
    if not chosen:
        raise ValueError(f'No usable C{args.case:02}R{args.run:02} folder found under {args.data_root}. '
                         'Use --list or --folder PATH. FAILED files are excluded.')
    return chosen['folder']


def resolve_cache(folder: Path, tid: int, args):
    mode = args.mode
    if args.cache_file is not None:
        cache = json.loads(args.cache_file.read_text(encoding='utf-8'))
        if Path(cache.get('source_folder','')).resolve() != folder.resolve():
            raise ValueError('Supplied --cache-file belongs to a DIFFERENT recording folder')
        if cache.get('mode') != mode:
            raise ValueError(f'Cache mode {cache.get("mode")} differs from --mode {mode}')
        # Refuse mismatched source files/settings that could silently misalign timestamps.
        expected = source_signature(folder,mode,args.lookahead,args.window,args.max_frames)
        if cache.get('source_signature') != expected:
            raise ValueError('Supplied compensation cache is stale/differs in window or max-frames. '
                             'Omit --cache-file to recompute correctly.')
        print(f'Reusing compatible cache {args.cache_file}', flush=True)
        return cache
    return build_cache(tid,folder,args.cache_dir or (args.out / '_cache'),
                       mode=mode,lookahead=args.lookahead,window=args.window,
                       max_frames=args.max_frames,force=args.force_recompute)


def tracker_params(args, config):
    cfg = TrackerSettings.compensated_movers(strict=args.strict_tracking)
    valid = set(cfg.__dataclass_fields__)
    for key, value in config.items():
        if key == 'mover_threshold_m_s':
            continue
        if key not in valid:
            raise ValueError(f'Unknown tracker setting in configuration CSV: {key}')
        setattr(cfg,key,value)
    # Same overrides as the sweep runner. These win even if config CSV contains them.
    cfg.min_range_m = args.min_object_range_m
    cfg.require_motion_displacement = args.confirm_trajectory_motion
    cfg.kalman_guided_recovery = not args.no_kalman_guided_recovery
    cfg.tentative_guided_recovery = not args.no_tentative_guided_recovery
    return cfg


def world_to_radar(tracker, quat):
    """Return the inverse of the current tracker pose for chart overlays."""
    if quat is None:
        return None
    rotation = Rotation.from_quat(quat) * Rotation.from_matrix(R_IMU_FROM_RADAR)
    if tracker.yaw_align is not None:
        rotation = tracker.yaw_align * rotation
    return rotation.inv()


def radar_positions(positions, radar_origin, world_to_local):
    """Project a group of world positions into the same current radar plane."""
    xyz = np.asarray(positions) - radar_origin
    if world_to_local is not None:
        xyz = world_to_local.apply(xyz)
    return [[finite(x), finite(y)] for x, y in xyz[:, :2]]


def replay_alert_settings(min_range_m):
    return AlertSettings(min_range_m=min_range_m, min_pooled_points=4,
                         min_current_points=3, min_supporting_frames=2,
                         min_recent_strong_observations=3)


def export_frames(cache, args, params):
    cfg = tracker_params(args,params)
    tracker = WorldObjectTracker(cfg, assume_stationary=(args.mode=='stationary-reference'))
    alerts = AlertDecisionEngine(replay_alert_settings(args.min_object_range_m))
    threshold = float(params.get('mover_threshold_m_s',args.mover_threshold))
    acceptable = ({'still'} if args.mode=='stationary-reference'
                  else {'radar','still','interp'})
    start_t = float(cache.get('recording_start_t',cache['frames'][0]['t']))
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=12))
    output = []
    for n, f in enumerate(cache['frames']):
        ts, fn, raw, src = f['t'], f['fnum'], f['raw'], f['src']
        sig = f.get('sigma')
        trusted = src in acceptable and f['quat'] is not None and f['velocity'] is not None
        if args.mode != 'stationary-reference':
            trusted = (trusted and sig is not None and math.isfinite(float(sig)) and float(sig)<=0.50)
        movers = extract_movers(raw,{'comp':f['comp'],'src':src},
                                threshold_m_s=threshold,
                                trusted_sources=acceptable if trusted else ())
        trusted = bool(trusted and movers.trusted)
        if args.cluster_input=='hybrid' and trusted:
            spatial=[(r['x_m'],r['y_m'],r['z_m'],r['doppler_comp_m_s'],raw[r['point_index']][4])
                     for r in movers.records]
            indices=[r['point_index'] for r in movers.records]
        elif args.cluster_input=='hybrid':
            spatial,indices=[],[]
        else:
            spatial,indices=movers.points,movers.indices
        # Pre-match Kalman prediction from the ACTUAL live Track states. This
        # is the exact F x part of Track.predict, before the current measurement.
        pred_world={}
        for tr in tracker.tracks:
            dt=max(0.,min(ts-tr.t,.25))
            p=tr.x[:3]+dt*tr.x[3:]
            pred_world[tr.id]=p.tolist()
        result=tracker.update(ts,fn,spatial,quat=f['quat'],ego_velocity=f['velocity'],
                              ego_source=src if trusted else 'none',
                              point_indices=indices,doppler_already_compensated=True,
                              motion_seed_indices=movers.indices if args.cluster_input=='hybrid' else None,
                              motion_gate_birth=args.cluster_input=='hybrid')
        decision=alerts.update(ts,fn,result,imu_pose_available=f['quat'] is not None,
                               capture_to_process_s=0.0)
        # Make per-frame raw coordinates/values compact. The plot uses x/y from
        # the same original frame in *all six panels*.
        raw_points=[[finite(p[0]),finite(p[1]),finite(p[3]),finite(p[4]),finite(p[2])]
                    for p in raw]
        comp_records=[[int(p['point_index']),finite(p['doppler_comp_m_s']),
                       1 if p['is_mover'] else 0] for p in movers.records]
        instant_clusters=[{'members':list(map(int,c['point_indices'])),
                           'center':[c['x_m'],c['y_m']], 'n':int(c['count'])}
                          for c in result['raw_clusters']]
        candidates=[]
        for i,c in enumerate(result['debug_candidates']):
            ids=list(map(int,c['point_indices']))
            # Candidate centers for drawing in radar-local coordinates. Actual
            # association scores still come from the unmodified native tracker.
            if ids:
                center=[finite(np.median([raw[j][0] for j in ids])),
                        finite(np.median([raw[j][1] for j in ids]))]
            else:
                center=[None,None]
            candidates.append({'num':i,'members':ids,'center':center,
                               'birth':bool(c['birth_ok']),
                               'recovery':bool(c['recovery_only']),
                               'n':int(c['current_points']),
                               'frames':int(c['supporting_frames'])})
        tracks=[]
        assigned=[]
        current_world = {tr.id: tr.x[:3].copy() for tr in tracker.tracks}
        current_rotation = world_to_radar(tracker, f['quat'])
        for tr in result['tracks']:
            tid=int(tr['id'])
            center=[tr['lateral_m'],tr['forward_m']]
            trail = trails[tid]
            trail.append((ts, current_world[tid]))
            # Past states must share the current sensor pose before connecting
            # them. Old radar-local coordinates move with the walker.
            history = [position for stamp, position in trail if ts - stamp < 1.0
                       and current_rotation is not None]
            prediction = pred_world.get(tid)
            if prediction is not None:
                history.append(prediction)
            trail_xy = radar_positions(history, tracker.pos_world, current_rotation) if history else []
            predicted = trail_xy.pop() if prediction is not None else None
            point_ids=list(map(int,tr['current_point_indices']))
            age=float(tr.get('measurement_age_s') or 0.)
            trrow={'id':tid,'xy':center,'pred':predicted,'confirmed':bool(tr['confirmed']),
                   'status':tr['status'],'display':tr.get('display_state','hidden'),
                   'method':tr.get('association_kind','?'),
                   'fresh':bool(point_ids),'members':point_ids,
                   'speed':finite(tr['speed_m_s']),
                   'meas_age':finite(age),
                   'trail':trail_xy}
            tracks.append(trrow)
            if point_ids and trrow['method'] in ('pooled','reacquired','kalman_guided',
                                                    'tentative_guided'):
                assigned.append({'track':tid,'members':point_ids,
                                 'from':predicted,'to':center,'method':trrow['method']})
        for tid in trails.keys() - current_world.keys():
            del trails[tid]
        # Mirror the v14 live display rule: actual CURRENT-frame indices may
        # show for a confirmed track even if its evidence is weak. Never
        # fabricate points for coasting predictions. Tracker already applies
        # the 3D min range; do not incorrectly recheck it in 2D here.
        final=[{'id':t['id'],'members':t['members'],'xy':t['xy'],
                'status':t['status'],'display':t['display'],'speed':t['speed']}
               for t in tracks if t['confirmed'] and t['fresh']
               and t['display'] in ('fresh_supported','fresh_weak')]
        tentative=[{'id':t['id'],'members':t['members'],'xy':t['xy'],
                    'status':t['status'],'display':t['display'],'speed':t['speed']}
                   for t in tracks if not t['confirmed'] and t['fresh']
                   and t['display']=='tentative_fresh']
        diag=result.get('assignment_diagnostics',{})
        output.append({'fn':fn,'t':finite(ts-start_t), 'quality':src,'trusted':trusted,
            'sigma':finite(sig),'ego_speed':finite(np.linalg.norm(f['velocity'])) if f['velocity'] else None,
            'raw':raw_points,'comp':comp_records,'clusters':instant_clusters,
            'candidates':candidates,'assignments':assigned,'tracks':tracks,
            'final':final,'tentative':tentative,
            'alert':bool(decision.get('alert_triggered',False)),
            'diag':{key:int(value) for key,value in diag.items()},
            'counts':{'raw':len(raw_points),'comp':len(comp_records),
                      'moving':len(movers.indices),'dbscan':len(instant_clusters),
                      'candidates':len(candidates),'matches':len(assigned),
                      'kalman':len(tracks),'confirmed':len(final),
                      'tentative':len(tentative)},
            'reason':movers.reason if not trusted else ''})
        if (n+1)%100==0:
            print(f'  replayed {n+1}/{len(cache["frames"])} frames',flush=True)
    return output


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--data-root',type=Path,default=Path('campaign_data'))
    ap.add_argument('--case',type=int,help='Campaign case ID, e.g. 42')
    ap.add_argument('--run',type=int,help='Campaign repetition, e.g. 1')
    ap.add_argument('--folder',type=Path,help='Use a specific recording directory')
    ap.add_argument('--variant',choices=['auto','original','redo'],default='auto')
    ap.add_argument('--list',action='store_true',help='List discovered case and run numbers; exit')
    ap.add_argument('--out',type=Path,default=Path('replays'))
    ap.add_argument('--cache-dir',type=Path,help='Reuse/write existing sweep compensation cache here')
    ap.add_argument('--cache-file',type=Path,help='Existing matching sweep cache JSON; validates provenance')
    ap.add_argument('--force-recompute',action='store_true')
    ap.add_argument('--mode',choices=['cached-lag','offline-window','stationary-reference'],default='cached-lag')
    ap.add_argument('--lookahead',type=int,default=2)
    ap.add_argument('--window',type=int,default=6)
    ap.add_argument('--mover-threshold',type=float,default=.35)
    ap.add_argument('--min-object-range-m',type=float,default=3.5)
    ap.add_argument('--cluster-input',choices=['hybrid','movers'],default='hybrid')
    ap.add_argument('--strict-tracking',action='store_true')
    ap.add_argument('--confirm-trajectory-motion',action='store_true')
    ap.add_argument('--no-kalman-guided-recovery',action='store_true',
                    help='A/B baseline: disable v14 Kalman-neighborhood reacquisition')
    ap.add_argument('--no-tentative-guided-recovery',action='store_true',
                    help='A/B v14 baseline: keep confirmed recovery, disable v15 tentative ROIs')
    ap.add_argument('--config-file',type=Path,help='Sweep ranked_configs_all_runs.csv')
    ap.add_argument('--config-id',type=int,help='Configuration ID in the ranked CSV; 0 for baseline')
    ap.add_argument('--max-frames',type=int,default=0,help='Limit source frames for quick test')
    ap.add_argument('--open',action='store_true',help='Open resulting self-contained HTML in a browser')
    a=ap.parse_args(argv)
    if a.list:
        found=discover(a.data_root.resolve())
        for (c,r), options in sorted(found.items()):
            pick=choose(options,a.variant)
            if pick:
                print(f'C{c:02}R{r:02}: {pick["name"]}')
        return 0
    if a.case is not None and a.case in (19,27):
        ap.error('Cases 19 and 27 are absent from your test plan')
    if a.case is not None and not (1<=a.case<=60):
        ap.error('--case must be 1..60')
    if a.mode=='stationary-reference' and a.case is not None:
        from sweep_tracking_v13 import STATIONARY_RADAR_CASES
        if a.case not in STATIONARY_RADAR_CASES:
            ap.error('stationary-reference only valid for physically stationary radar cases')
    if a.window < 3 or a.lookahead < 0 or a.lookahead>=a.window:
        ap.error('Need --window >=3 and 0 <= --lookahead < --window')
    try:
        folder=source_dir(a)
        case=a.case if a.case is not None else 0
        params=read_params(a.config_file,a.config_id)
        cfg=tracker_params(a,params)
        cache=resolve_cache(folder,case,a)
        if not cache['frames']:
            raise ValueError('No processed frames. Check IMU.csv timestamps and compensation settings')
        print('Replaying',folder.name,'using',a.mode,'/ baseline' if not params else f'/ sweep config {a.config_id}',flush=True)
        frames=export_frames(cache,a,params)
        alert_cfg = replay_alert_settings(a.min_object_range_m)
        meta={'recording':folder.name,'folder':str(folder),
              'case':a.case,'run':a.run,'mode':a.mode,
              'lookahead':a.lookahead,'window':a.window,
              'threshold':float(params.get('mover_threshold_m_s',a.mover_threshold)),
              'min_range':a.min_object_range_m,
              'alert_zone': {'min_range': alert_cfg.min_range_m,
                             'max_range': alert_cfg.max_range_m,
                             'min_forward': alert_cfg.min_forward_m,
                             'max_lateral': alert_cfg.max_abs_lateral_m},
              'cluster_input':a.cluster_input,
              'config_id':a.config_id,'params':params,
              'source_frames':cache['total_source_frames'],
              'processed_frames':len(frames),
              'tracker_settings':{k:finite(v) if isinstance(v,(int,float)) and not isinstance(v,bool) else v
                                  for k,v in vars(cfg).items()}}
        payload={'meta':meta,'frames':frames}
        template=(HERE/'player.html').read_text(encoding='utf-8')
        embedded=json.dumps(payload,separators=(',', ':'),allow_nan=False,ensure_ascii=False)
        embedded=embedded.replace('</','<\\/').replace('\u2028','\\u2028').replace('\u2029','\\u2029')
        if '<!--REPLAY_DATA-->' not in template:
            raise ValueError('Missing replay insertion point in player.html')
        html=template.replace('<!--REPLAY_DATA-->',embedded)
        a.out.mkdir(parents=True,exist_ok=True)
        name=f'{folder.name}_config_{a.config_id if a.config_id is not None else "baseline"}.html'
        destination=a.out/name
        destination.write_text(html,encoding='utf-8')
        print(f'Wrote {destination.resolve()} ({destination.stat().st_size/1024/1024:.2f} MB, {len(frames)} frames)',flush=True)
        print('Open directly in any modern browser; no web server or network required.',flush=True)
        if a.open:
            webbrowser.open(destination.resolve().as_uri())
        return 0
    except (ValueError,FileNotFoundError,KeyError) as e:
        ap.error(str(e))


if __name__=='__main__':
    raise SystemExit(main())
