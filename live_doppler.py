"""Causal Doppler compensation and queued live frame processing."""

import csv
import math
import queue
import threading
import time
from collections import deque
from pathlib import Path

class LiveDoppler:
    def __init__(self, output: Path, history_frames=400):
        self.output = output
        self.lock = threading.Lock()
        self.entries = deque(maxlen=history_frames)   # ~20 s at 18 frames/s
        self.seq = 0
        self.q = queue.Queue(maxsize=40)
        self.dropped = 0
        self.status = 'starting'
        self.C = None                                 # compensate.py, once imported
        self.imu = None                               # latest IMU sample
        self.still_since = None
        self.prev = None                              # previous frame (for pooling)
        self.last_good = None                         # (t, v) of the last good radar fit

    # ---------------------------------------------------------------- inputs ----
    def imu_sample(self, mono_ns, quat, gyro, accel):
        """Called from the IMU thread for every sample."""
        with self.lock:
            self.imu = (mono_ns / 1e9, tuple(quat), tuple(gyro), tuple(accel))

    def radar_frame(self, mono_ns, frame_num, points):
        """Called from the radar thread for every decoded frame. Never blocks."""
        try:
            self.q.put_nowait((mono_ns / 1e9, frame_num, [p[:5] for p in points]))
        except queue.Full:
            self.dropped += 1

    # ---------------------------------------------------------------- worker ----
    def run(self, stop: threading.Event):
        try:
            import numpy as np
            from scipy.spatial.transform import Rotation
            import ego_motion as C
            self.np, self.Rot, self.C = np, Rotation, C
            self.R_ir = Rotation.from_matrix(C.R_IMU_FROM_RADAR)
            self.static_thr = max(C.STATIC_MIN, C.STATIC_K * math.hypot(C.SIGMA_D, C.MODEL_SIGMA))
            self.status = 'running'
        except Exception as exc:
            self.status = (f'compensation off ({type(exc).__name__}: {exc}). '
                           'Install with: ./.venv/bin/pip install numpy scipy pandas')
            print('LIVE DOPPLER:', self.status, flush=True)
        log = None
        try:
            log_file = (self.output / 'live_ego.csv').open('w', newline='', encoding='utf-8')
            log = csv.writer(log_file)
            log.writerow(['host_monotonic_s', 'frame_num', 'source', 'imu_still',
                          'vx_m_s', 'vy_m_s', 'vz_m_s', 'n_points', 'inlier_frac', 'fit_ms'])
            n = 0
            while not stop.is_set():
                try:
                    t, fnum, pts = self.q.get(timeout=0.2)
                except queue.Empty:
                    continue
                row = self.process(t, fnum, pts)
                if row:
                    log.writerow(row)
                    n += 1
                    if n % 50 == 0:
                        log_file.flush()
            log_file.close()
        except Exception as exc:
            self.status = f'FAILED: {type(exc).__name__}: {exc}'
            print('LIVE DOPPLER FAILED:', repr(exc), flush=True)

    def _still(self, t):
        """IMU still detection, same rule as fixed-lag compensation (causal)."""
        C, np = self.C, self.np
        with self.lock:
            imu = self.imu
        if imu is None or t - imu[0] > 0.5:           # no IMU, or IMU data is stale
            return None, None
        q = np.array(imu[1], float)
        if abs(np.linalg.norm(q) - 1.0) > 0.1:        # BNO08x sends zeros at startup
            return None, None
        rot = self.Rot.from_quat(q)                   # (i, j, k, real) = scipy order
        a_lin = rot.apply(np.array(imu[3], float)) - np.array([0.0, 0.0, C.G])
        quiet = (np.linalg.norm(imu[2]) < C.ZUPT_GYRO and
                 np.linalg.norm(a_lin) < C.ZUPT_ACC)
        if not quiet:
            self.still_since = None
            return False, rot
        if self.still_since is None:
            self.still_since = imu[0]
        return imu[0] - self.still_since >= C.STILL_MIN_S, rot

    def process(self, t, fnum, pts):
        raw = [round(p[3], 3) for p in pts]
        if self.C is None:                            # raw graph only
            self._add(t, raw, [], None, 'off', 0.0)
            return None
        C, np = self.C, self.np
        start = time.perf_counter()
        P = np.array(pts, float).reshape(-1, 5)
        rng = np.linalg.norm(P[:, :3], axis=1)
        keep = rng > 0.1
        P, rng = P[keep], rng[keep]
        U = P[:, :3] / rng[:, None] if len(P) else np.zeros((0, 3))
        d = P[:, 3]
        snr = P[:, 4]
        med = np.median(snr) if len(snr) and np.median(snr) > 0 else 1.0
        w = np.clip(np.where(snr > 0, snr / med, 1.0), 0.25, 4.0) if len(snr) else snr

        still, rot = self._still(t)
        if rot is not None:                           # turn into gravity-levelled axes
            U = (rot * self.R_ir).apply(U) if len(U) else U

        # sparse frame: borrow the previous frame's points (same rule as ego_motion.py)
        Uf, df, wf = U, d, w
        if (len(d) < C.POOL_MIN_PTS and self.prev is not None
                and t - self.prev[0] <= C.POOL_MAX_DT_S):
            Uf = np.vstack([U, self.prev[1]]) if len(U) else self.prev[1]
            df = np.concatenate([d, self.prev[2]])
            wf = np.concatenate([w, self.prev[3]])
        self.prev = (t, U, d, w)

        recent = self.last_good is not None and t - self.last_good[0] <= C.MAX_GAP_S
        frac = float('nan')
        if still:
            v, src = np.zeros(3), 'still'
        else:
            res = None
            if len(df) >= C.FIT_MIN_PTS:
                res = C.robust_fit(Uf, df, wf, self.last_good[1] if recent else None)
            if (res is not None and res['frac'] >= C.RANSAC_MIN_INLIER
                    and np.linalg.norm(res['v']) <= C.MAX_SPEED):
                v, src, frac = res['v'], 'radar', res['frac']
                self.last_good = (t, v)
            elif recent:
                v, src = self.last_good[1], 'held'
            else:
                v, src = np.zeros(3), 'none'

        dc = C.wrap_doppler(d + U @ v) if len(d) else d
        comp = [[round(float(P[i, 0]), 3), round(float(P[i, 1]), 3), round(float(x), 3),
                 int(abs(x) < self.static_thr)] for i, x in enumerate(dc)]
        ms = (time.perf_counter() - start) * 1000
        self._add(t, raw, comp, [round(float(x), 3) for x in v], src, ms)
        return [f'{t:.6f}', fnum, src, still, *[f'{x:.4f}' for x in v],
                len(d), f'{frac:.3f}', f'{ms:.2f}']

    def _add(self, t, raw, comp, v, src, ms):
        with self.lock:
            self.seq += 1
            self.entries.append(dict(seq=self.seq, t=round(t, 4), raw=raw, comp=comp,
                                     v=v, src=src, ms=round(ms, 1)))

    # ----------------------------------------------------------------- output ---
    def since(self, seq):
        with self.lock:
            new = [e for e in self.entries if e['seq'] > seq]
        return dict(status=self.status, dropped=self.dropped, entries=new,
                    static_thr=getattr(self, 'static_thr', None))


def handle_api(path, live):
    """Returns the JSON-able reply for /api/doppler?since=N (live may be None)."""
    from urllib.parse import urlparse, parse_qs
    try:
        since = int(parse_qs(urlparse(path).query).get('since', ['0'])[0])
    except ValueError:
        since = 0
    if live is None:
        return dict(status='disabled (--no-live-doppler)', dropped=0, entries=[])
    return live.since(since)
