"""Plot the final N frames from dog_radar_point_logger.py in radar XYZ coordinates.
This plot assumes the radar was stationary during capture.
"""
import argparse
import csv
from collections import OrderedDict

import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('points_csv', help='Path to points.csv from radar logger')
p.add_argument('--last-frames', type=int, default=10)
p.add_argument('--save', help='Optional PNG output path')
args = p.parse_args()

if args.last_frames < 1:
    p.error('--last-frames must be >= 1')

frames = OrderedDict()
with open(args.points_csv, newline='', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        number = int(row['frame_num'])
        frames.setdefault(number, []).append(row)
        while len(frames) > args.last_frames:
            frames.popitem(last=False)

rows = [point for frame in frames.values() for point in frame]
if not rows:
    raise SystemExit('No radar points in CSV. Check frames.csv and radar configuration.')

xs = [float(row['x_m']) for row in rows]
ys = [float(row['y_m']) for row in rows]
vs = [float(row['doppler_m_s']) for row in rows]

fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(xs, ys, c=vs, cmap='coolwarm', s=20, alpha=0.8)
ax.scatter([0], [0], s=100, marker='^', color='black', label='Radar origin')
ax.set(xlabel='X: radar right (m)', ylabel='Y: radar forward (m)',
       title=f'Last {len(frames)} frames ({len(rows)} points)')
ax.set_aspect('equal', adjustable='box')
ax.grid(True, alpha=0.2)
ax.legend()
fig.colorbar(sc, ax=ax, label='Radial Doppler (m/s), signed')
fig.tight_layout()
if args.save:
    fig.savefig(args.save, dpi=180)
    print(f'Saved {args.save}')
else:
    plt.show()
