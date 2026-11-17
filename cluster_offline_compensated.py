"""Inspect *offline* teammate compensate.py point labels using DBSCAN.

Input is the offline `points_compensated.csv` from compensate.py, including
`is_mover`, `frame_num`, and `x_w,y_w,z_w`. We do not recompute compensation.
This is a post-compensation clustering diagnostic, not the real-time alert path.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from object_tracker import clusters_dbscan


def run(input_csv: Path, out_csv: Path, *, eps=.42, min_points=3):
    by_frame=defaultdict(list)
    with input_csv.open(newline='', encoding='utf-8') as f:
        reader=csv.DictReader(f)
        required={'frame_num','is_mover','x_w','y_w','z_w'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Expected offline compensate.py columns: {sorted(required)}')
        for row in reader:
            if row['is_mover'].strip().lower() not in ('true','1'):
                continue
            xyz=[float(row[k]) for k in ('x_w','y_w','z_w')]
            if np.isfinite(xyz).all():
                by_frame[int(row['frame_num'])].append(xyz)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    total=0
    with out_csv.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['frame_num','cluster_index','moving_points','x_w','y_w','z_w'])
        for frame_num, pts in sorted(by_frame.items()):
            p=np.asarray(pts,dtype=float)
            for j,ids in enumerate(clusters_dbscan(p,eps,min_points)):
                c=p[ids].mean(axis=0)
                w.writerow([frame_num,j,len(ids),*c])
                total+=1
    return {'frames_with_movers':len(by_frame),'clusters':total,'output':str(out_csv)}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('points_compensated_csv',type=Path)
    p.add_argument('--out',type=Path,default=Path('offline_mover_clusters.csv'))
    p.add_argument('--eps',type=float,default=.42)
    p.add_argument('--min-points',type=int,default=3)
    a=p.parse_args()
    print(run(a.points_compensated_csv,a.out,eps=a.eps,min_points=a.min_points))
