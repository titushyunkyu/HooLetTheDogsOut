#!/usr/bin/env python3
"""Select CxxRyy_DATE radar recordings and sweep the existing v13 replay across runs.

No live-tracker files are modified. FAILED recordings are skipped. In auto mode
REDO recordings take precedence over normal originals when both exist.
"""
from __future__ import annotations
import argparse
import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / 'sweep_tracking_v13.py'
PAT = re.compile(r'^C(?P<case>\d{1,2})R(?P<run>\d{1,2})(?:_|$)', re.I)
REDO = re.compile(r'(?:^|_)REDO(?P<revision>\d+)(?:_|$)', re.I)
DATE = re.compile(r'_(\d{8})(?:_|$)')
FAILED = re.compile(r'(?:^|_)FAILED\d*(?:_|$)', re.I)


def parse_nums(spec: str) -> list[int]:
    result = []
    for p in spec.split(','):
        p = p.strip()
        if not p:
            continue
        if '-' in p:
            a, b = p.split('-', 1)
            result.extend(range(int(a), int(b) + 1))
        else:
            result.append(int(p))
    return list(dict.fromkeys(result))


def discover(root: Path) -> dict[tuple[int,int],list[dict]]:
    all_found = defaultdict(list)
    for points in root.rglob('points.csv'):
        folder = points.parent
        m = PAT.match(folder.name)
        if not m or FAILED.search(folder.name):
            continue
        # Avoid selecting a failed folder if it happens to be nested.
        if any(FAILED.search(parent.name) for parent in folder.parents if parent != root.parent):
            continue
        r = REDO.search(folder.name)
        dm = DATE.search(folder.name)
        try:
            date_key = datetime.strptime(dm.group(1), '%m%d%Y').toordinal() if dm else 0
        except ValueError:
            date_key = 0
        all_found[(int(m['case']),int(m['run']))].append({
            'folder':folder.resolve(), 'redo':int(r['revision']) if r else 0,
            'name':folder.name, 'date_key':date_key,
        })
    return all_found


def choose(options: list[dict], variant: str) -> dict | None:
    if variant == 'original':
        options = [o for o in options if o['redo'] == 0]
    elif variant == 'redo':
        options = [o for o in options if o['redo'] > 0]
    if not options:
        return None
    # Newer RExx and later date win, but print the selected folder for transparency.
    return sorted(options,key=lambda o:(o['redo'],o['date_key'],o['name']),reverse=True)[0]


def save_rows(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction='ignore')
        w.writeheader();w.writerows(rows)


def load_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def aggregate(out:Path, executed:list[dict]):
    # Use the original sweep's scoring routine so aggregate rankings are comparable.
    sys.path.insert(0,str(HERE))
    from sweep_tracking_v13 import score_combo
    by_config=defaultdict(list)
    all_rows=[]
    param_by_id={}
    numeric={'frames','duration_s','trusted_frame_fraction','positive_frames',
        'negative_frames','confirmed_coverage','moving_coverage','blink_events',
        'blink_per_min','longest_blank_s','unique_confirmed_ids','pooled_matches_total',
        'recovery_matches_total','unmatched_existing_total','gated_pairs_total',
        'confirmed_but_final_blank_frames','excess_track_fraction',
        'negative_moving_frame_fraction','false_alerts_negative',
        'alert_events_positive','alert_events_total'}
    for item in executed:
        rows = load_rows(item['out']/'per_trial_metrics.csv')
        for row in rows:
            cid=int(row['config_id'])
            params=row['parameters']
            if cid in param_by_id and param_by_id[cid]!=params:
                raise RuntimeError(f'Configurations differ across runs at ID {cid}')
            param_by_id[cid]=params
            enriched={'run_id':item['run'], 'recording_folder':item['folders'][int(row['trial_id'])],**row}
            all_rows.append(enriched)
            normalized={k:(float(v) if k in numeric and v not in ('',None) else None if k in numeric else v)
                        for k,v in row.items()}
            by_config[cid].append(normalized)
    save_rows(out/'per_trial_metrics_all_runs.csv',all_rows)
    rankings=[]
    for cid, rows in by_config.items():
        ranks=score_combo(rows)
        rankings.append({'config_id':cid,'parameters':param_by_id[cid],
                         'recordings_evaluated':len(rows),'runs_evaluated':len(executed),**ranks})
    rankings.sort(key=lambda d:(d['proxy_score'] is not None,d['proxy_score'] or -1e12),reverse=True)
    save_rows(out/'ranked_configs_all_runs.csv',rankings)
    return rankings


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--cases',required=True,help='Case IDs, e.g. 1,2,17,18 or 1-6')
    ap.add_argument('--runs',default='all',help='Run IDs e.g. 1,2,3 or all')
    ap.add_argument('--data-root',type=Path,default=Path('campaign_data'))
    ap.add_argument('--out',type=Path,default=Path('sweep_campaign_results'))
    ap.add_argument('--variant',choices=['auto','original','redo'],default='auto',
                    help='auto prefers successful REDO over original; FAILED always skipped')
    ap.add_argument('--preset',choices=['small','continuity','sensitivity'],default='small')
    ap.add_argument('--grid-file',type=Path)
    ap.add_argument('--max-frames',type=int,default=0)
    ap.add_argument('--max-combinations',type=int,default=120)
    ap.add_argument('--mode',choices=['cached-lag','stationary-reference','offline-window'],default='cached-lag')
    ap.add_argument('--lookahead',type=int,default=2)
    ap.add_argument('--window',type=int,default=6)
    ap.add_argument('--mover-threshold',type=float,default=.35)
    ap.add_argument('--min-object-range-m',type=float,default=3.5)
    ap.add_argument('--cluster-input',choices=['hybrid','movers'],default='hybrid')
    ap.add_argument('--confirm-trajectory-motion',action='store_true')
    ap.add_argument('--write-traces',action='store_true')
    ap.add_argument('--list-only',action='store_true',help='Print selected recordings and exit')
    a=ap.parse_args(argv)
    ids=parse_nums(a.cases)
    if any(i not in (set(range(1,61))-{19,27}) for i in ids):
        ap.error('Case IDs must be 1-60 except 19 and 27')
    discovered=discover(a.data_root.resolve())
    runs=sorted({r for c,r in discovered if c in ids}) if a.runs=='all' else parse_nums(a.runs)
    if not runs:
        ap.error('No matching CxxRyy_DATE folders containing points.csv found below --data-root')
    if a.mode=='stationary-reference' and any(i in set(range(17,33))|set(range(41,49))|{52,53,54,58,59,60} for i in ids):
        ap.error('stationary-reference cannot be used with moving-radar case IDs')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    selected=[];grouped={}
    for rid in runs:
        selected_for_run={}
        for tid in ids:
            pick=choose(discovered.get((tid,rid),[]),a.variant)
            if not pick:
                print(f'SKIP C{tid:02d}R{rid:02d}: no valid {a.variant} points.csv folder',flush=True)
                continue
            selected_for_run[tid]=str(pick['folder'])
            selected.append({'case_id':tid,'run_id':rid,'folder':str(pick['folder']),
                             'variant':'redo' if pick['redo'] else 'original'})
            print(f'C{tid:02d}R{rid:02d} -> {pick["name"]} ({selected[-1]["variant"]})',flush=True)
        if selected_for_run:
            grouped[rid]=selected_for_run
    save_rows(out/'selected_recordings.csv',selected)
    if a.list_only:
        print(f'\nFound {len(selected)} valid selected recordings. No processing performed.')
        return 0
    if not grouped:
        ap.error('No usable recordings selected')
    executed=[]
    for rid, folders in grouped.items():
        if len(folders)<2:
            print(f'SKIP R{rid:02d}: only {len(folders)} cases; need >=2 for a meaningful sweep',flush=True)
            continue
        this=out/f'R{rid:02d}'
        this.mkdir(parents=True,exist_ok=True)
        mapfile=this/'trial_map.csv'
        save_rows(mapfile,[{'trial_id':tid,'path':folder} for tid,folder in sorted(folders.items())])
        cmd=[sys.executable,str(SCRIPT),'--data-root',str(a.data_root.resolve()),
             '--map',str(mapfile),'--trials',','.join(map(str,sorted(folders))),
             '--out',str(this),'--mode',a.mode,'--preset',a.preset,
             '--lookahead',str(a.lookahead),'--window',str(a.window),
             '--mover-threshold',str(a.mover_threshold),
             '--min-object-range-m',str(a.min_object_range_m),
             '--cluster-input',a.cluster_input,
             '--max-frames',str(a.max_frames),'--max-combinations',str(a.max_combinations)]
        if a.grid_file:cmd.extend(['--grid-file',str(a.grid_file.resolve())])
        if a.confirm_trajectory_motion:cmd.append('--confirm-trajectory-motion')
        if a.write_traces:cmd.append('--write-traces')
        print(f'\n=== Sweeping R{rid:02d} ({len(folders)} cases) ===',flush=True)
        subprocess.run(cmd,check=True)
        executed.append({'run':rid,'out':this,'folders':folders})
    if not executed:
        ap.error('No run had at least 2 usable case recordings')
    rankings=aggregate(out,executed)
    print('\nCOMBINED RESULT: ',out/'ranked_configs_all_runs.csv')
    print('Per trial/run:  ',out/'per_trial_metrics_all_runs.csv')
    print('Selected input: ',out/'selected_recordings.csv')
    if rankings:
        print('Top proxy candidate, NOT ground-truth accuracy:',json.dumps(rankings[0],indent=2))
    return 0

if __name__=='__main__':
    raise SystemExit(main())
