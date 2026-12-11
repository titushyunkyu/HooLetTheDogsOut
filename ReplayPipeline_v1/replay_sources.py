"""Find recordings and prepare time-aligned frames for offline pipeline replay."""

from bisect import bisect_left
from collections import defaultdict, deque
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from offline_window_compensation import OfflineWindowCompensator
from radar_uart import HEADER, decode_frame, packets_from_file


ROOT = Path(__file__).resolve().parent.parent
CACHE_VERSION = 'v1.0'
PAT = re.compile(r'^C(?P<case>\d{1,2})R(?P<run>\d{1,2})(?:_|$)', re.I)
REDO = re.compile(r'(?:^|_)REDO(?P<revision>\d+)(?:_|$)', re.I)
DATE = re.compile(r'_(\d{8})(?:_|$)')
FAILED = re.compile(r'(?:^|_)FAILED\d*(?:_|$)', re.I)
STATIONARY_RADAR_CASES = set(range(1, 17)) | set(range(33, 41)) | {49, 50, 51, 55, 56, 57}


def discover(root: Path) -> dict[tuple[int,int],list[dict]]:
    all_found = defaultdict(list)
    for points in root.rglob('points.csv'):
        folder = points.parent
        m = PAT.match(folder.name)
        if not m or FAILED.search(folder.name):
            continue
        # skip captures inside failed run folders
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
    # prefer the newest redo, then the newest date
    return sorted(options,key=lambda o:(o['redo'],o['date_key'],o['name']),reverse=True)[0]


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
            except (TypeError, ValueError, KeyError):
                continue
    expected_counts = {}
    fp = folder / 'frames.csv'
    if fp.exists():
        with fp.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                try:
                    times[int(row['frame_num'])] = int(row['host_monotonic_ns']) / 1e9
                    expected_counts[int(row['frame_num'])] = int(row['num_points'])
                except (TypeError, ValueError, KeyError):
                    continue
    selected = sorted(times.items())
    if max_frames:
        selected = selected[:max_frames]
    frames = []
    incomplete = set()
    for fn, t in selected:
        arr = point_rows.get(fn, [])
        arr.sort(key=lambda x: x[0])
        # point indices must still match the raw frame
        indices = [k for k, _ in arr]
        if (indices != list(range(len(indices))) or
                len(indices) != expected_counts.get(fn, len(indices))):
            incomplete.add(fn)
        frames.append((t, fn, [p for _, p in arr]))
    if incomplete:
        restored = recover_points(folder / 'frames.bin', incomplete)
        frames = [(t, fn, restored.get(fn, points)) for t, fn, points in frames
                  if fn not in incomplete or fn in restored]
        print(f'  recovered {len(restored)} frames from UART; '
              f'skipped {len(incomplete) - len(restored)} incomplete frames', flush=True)
    if not frames:
        raise ValueError(f'{folder.name} has no replayable radar frames')
    return frames


def recover_points(path, frames):
    """Read original packets when the point CSV is incomplete."""
    if not path.is_file():
        return {}
    restored = {}
    try:
        for packet in packets_from_file(path):
            if HEADER.unpack_from(packet)[4] not in frames:
                continue
            try:
                frame, _, _, _, points = decode_frame(packet)
            except ValueError:
                continue
            cloud = [p[:5] for p in points]
            if not all(math.isfinite(v) for point in cloud for v in point):
                continue
            restored[frame] = cloud
            if len(restored) == len(frames):
                break
    except ValueError as exc:
        print(f'  stopped reading UART capture: {exc}', flush=True)
    return restored

def pose_at(imu, ts, max_age=.12):
    if not imu:
        return None
    # use a nearby sample if we cannot interpolate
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
    files = [folder / 'points.csv', folder / 'frames.csv', folder / 'frames.bin', folder / 'imu.csv',
             Path(__file__), ROOT / 'offline_window_compensation.py', ROOT / 'ego_motion.py']
    signatures = []
    for p in files:
        if p.exists():
            st = p.stat()
            signatures.append([str(p.resolve()),st.st_size,st.st_mtime_ns])
    return hashlib.sha256(json.dumps([CACHE_VERSION,mode,lookahead,window,max_frames,signatures]).encode()).hexdigest()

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
    # use the IMU samples that had arrived by this radar frame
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
            # same IMU history as live tracking
            samples = imu[max(0,i-450):i]
            outcome = compensator.compensate(win, samples)
            if outcome is None:
                continue
            target, entry, _stats = outcome
        tt, fnum, raw_target = target
        if mode == 'stationary-reference':
            quat = [0.,0.,0.,1.]
        else:
            # use the live tracker’s shorter pose history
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
