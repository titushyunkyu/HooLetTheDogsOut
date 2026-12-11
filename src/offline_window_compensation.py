"""Fit a short window of radar frames and publish one frame a little late."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp


def _load_original():
    from src import ego_motion as C
    return C


def build_imu_data(samples, C):
    """Turn (time, quat, gyro, accel) samples into the pose and stillness history."""
    valid = []
    for item in samples:
        try:
            t, quat, gyro, accel = item
            q = np.asarray(quat, float)
            g = np.asarray(gyro, float)
            a = np.asarray(accel, float)
            if (np.isfinite(t) and q.shape == (4,) and g.shape == (3,) and
                    a.shape == (3,) and np.isfinite(q).all() and
                    np.isfinite(g).all() and np.isfinite(a).all() and
                    abs(np.linalg.norm(q) - 1) <= 0.1):
                valid.append((float(t), q, g, a))
        except (ValueError, TypeError):
            continue
    if len(valid) < 3:
        return None
    valid.sort(key=lambda row: row[0])
    unique = []
    for row in valid:
        if not unique or row[0] > unique[-1][0]:
            unique.append(row)
    if len(unique) < 3:
        return None
    times = np.array([row[0] for row in unique])
    q_wi = Rotation.from_quat(np.vstack([row[1] for row in unique]))
    gyro = np.vstack([row[2] for row in unique])
    accel = np.vstack([row[3] for row in unique])
    a_lin = q_wi.apply(accel) - np.array([0., 0., C.G])
    still = ((np.linalg.norm(gyro, axis=1) < C.ZUPT_GYRO) &
             (np.linalg.norm(a_lin, axis=1) < C.ZUPT_ACC))
    edges = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0]))
    for start, end in zip(edges[::2], edges[1::2]):
        if times[end - 1] - times[start] < C.STILL_MIN_S:
            still[start:end] = False
    return dict(t=times, q_wi=q_wi, slerp=Slerp(times, q_wi), gyro=gyro,
                acc=accel, lin=None, still=still)


class OfflineWindowCompensator:
    """Compute center-frame output by calling the original offline pipeline."""

    def __init__(self, lookahead_frames=2, window_frames=6, cached=False):
        if not 1 <= lookahead_frames < window_frames:
            raise ValueError('lookahead must be >=1 and < window size')
        if window_frames < lookahead_frames + 3:
            raise ValueError('include at least two past frames for an offline fit')
        self.C = _load_original()
        self.lookahead_frames = int(lookahead_frames)
        self.window_frames = int(window_frames)
        self.R_ir = Rotation.from_matrix(self.C.R_IMU_FROM_RADAR)
        self.cached = bool(cached)
        self._fit_cache = {}  # reuse fits as the window slides

    def compensate(self, frames, imu_samples):
        """Return the target frame, corrected points, and fit stats."""
        C = self.C
        frames = list(frames)
        if len(frames) < self.window_frames:
            return None
        frames = frames[-self.window_frames:]
        target_i = len(frames) - 1 - self.lookahead_frames  # leave newer frames for the fit
        t_target, fnum_target, pts_target = frames[target_i]
        imu = build_imu_data(imu_samples, C)
        if imu is None:
            return self._invalid(frames[target_i], 'none', 'IMU window unavailable')
        # drop later frames if their IMU samples haven't come in
        original_window_length = len(frames)
        latest_covered_t = float(imu['t'][-1]) + 0.050
        while (len(frames) > target_i + 1 and
               frames[-1][0] + C.TIME_OFFSET_S > latest_covered_t):
            frames.pop()
        imu_trimmed_frames = original_window_length - len(frames)
        if frames[-1][0] + C.TIME_OFFSET_S > latest_covered_t:
            return self._invalid(frames[target_i], 'none',
                                 'target frame newer than usable IMU samples')
        # give the IMU up to 50 ms to catch up
        latest_radar_t = max(t for t, _, _ in frames) + C.TIME_OFFSET_S
        hold_s = max(0., latest_radar_t - imu['t'][-1])
        if hold_s > 0.050:
            return self._invalid(frames[target_i], 'none',
                                 f'IMU too stale for window: {hold_s:.3f}s')
        if hold_s > 0.:
            data = list(imu_samples)
            data.append((latest_radar_t + 1e-5, imu['q_wi'][-1].as_quat(),
                         imu['gyro'][-1], imu['acc'][-1]))
            imu = build_imu_data(data, C)
        if min(t for t, _, _ in frames) + C.TIME_OFFSET_S < imu['t'][0]:
            return self._invalid(frames[target_i], 'none', 'IMU recording starts after window')

        all_rows, target_indices = [], []
        for frame_index, (t, fnum, pts) in enumerate(frames):
            if not (imu['t'][0] <= t + C.TIME_OFFSET_S <= imu['t'][-1]):
                return self._invalid(frames[target_i], 'none', 'IMU does not bracket radar window')
            for point_index, pt in enumerate(pts):
                if len(pt) < 5:
                    continue
                try:
                    x, y, z, d, snr = [float(v) for v in pt[:5]]
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(v) for v in (x, y, z, d, snr)):
                    continue
                if math.sqrt(x*x + y*y + z*z) <= 0.1:
                    continue
                if frame_index == target_i:
                    target_indices.append(point_index)
                all_rows.append((t, int(fnum), x, y, z, d, snr,
                                 frame_index, point_index))
        if not all_rows:
            return self._invalid(frames[target_i], 'none', 'no valid radar points')
        df = pd.DataFrame(all_rows, columns=[
            't', 'frame_num', 'x_m', 'y_m', 'z_m', 'doppler_m_s',
            'snr_ti_units', 'window_frame', 'original_index'])
        # empty radar frames still count toward the window
        grouped = list(df.groupby('window_frame', sort=True).indices.items())
        rows = [np.asarray(idx, int) for _, idx in grouped]
        nums = np.array([frames[frame_i][1] for frame_i, _ in grouped], int)
        ts = np.array([frames[frame_i][0] + C.TIME_OFFSET_S for frame_i, _ in grouped], float)
        # too few frames to refit the timestamps
        w, _ = C.point_weights(df)
        result = (self._run_cached(df, imu, rows, nums, ts, w, fnum_target)
                  if self.cached else
                  C.run_pipeline(df, imu, self.R_ir, rows, nums, ts, w))
        if result is None:
            return self._invalid(frames[target_i], 'none', 'no overlapping valid frames')
        processed_frames, anchors, yaw, _start = result
        target = next((fr for fr in processed_frames if fr['frame'] == fnum_target), None)
        if target is None:
            return self._invalid(frames[target_i], 'none', 'target frame not processed')
        dc = C.wrap_doppler(target['d'] + target['U_n'] @ target['v'])
        dc_by_index = dict(zip(df.iloc[target['idx']]['original_index'].to_numpy(int), dc))
        # put the corrected values back in raw point order
        comp = [[round(float(p[0]), 3), round(float(p[1]), 3),
                 round(float(dc_by_index[i]), 3),
                 int(abs(float(dc_by_index[i])) < C.STATIC_MIN)]
                for i, p in enumerate(pts_target) if i in dc_by_index]
        src = target.get('source', 'none')
        # the tracker wants velocity back in IMU world axes
        velocity_imu_world = yaw.inv().apply(target['v'])
        cov = target['cov']
        sigma_max = float(np.sqrt(np.max(np.diag(cov))))
        entry = dict(t=round(t_target, 4), frame_num=fnum_target, src=src,
                     v=[round(float(v), 6) for v in velocity_imu_world],
                     comp=comp, raw=[round(float(p[3]), 3) for p in pts_target],
                     ms=0.0, sigma_max_m_s=round(sigma_max, 4),
                     offline_fit_status=target.get('fit_status', 'unknown'),
                     offline_inlier_fraction=round(float(target.get('inlier', 0)), 3))
        stats = dict(source=src, target=fnum_target, points=len(comp),
                     window=len(frames), sigma_max_m_s=sigma_max,
                     imu_tail_hold_ms=hold_s*1000,
                     imu_trimmed_frames=imu_trimmed_frames,
                     effective_future_frames=len(frames) - 1 - target_i)
        entry['imu_tail_hold_ms'] = round(hold_s*1000, 1)
        entry['imu_trimmed_frames'] = imu_trimmed_frames
        entry['effective_future_frames'] = len(frames) - 1 - target_i
        return frames[target_i], entry, stats

    def _run_cached(self, df, imu, rows, nums, ts, weights, target_frame_num):
        """Reuse the first fits and run the guided pass on the target frame."""
        C = self.C
        inside = (ts >= imu['t'][0]) & (ts <= imu['t'][-1])
        if not inside.any():
            return None
        t0 = ts[inside][0]
        yaw, start = C.nav_rotation(imu['slerp'], self.R_ir, t0)
        frames = C.build_frames(df, imu, yaw, self.R_ir, rows, nums, ts, weights)
        if not frames:
            return None
        C.add_imu_velocity(frames, imu, yaw)
        for fr in frames:
            fr.update(fit_v=None, fit_cov=None, inlier=0., n_pool=0,
                      inl_own=np.zeros(len(fr['d']), bool), fit_status='no_fit')
        Rmat = yaw.as_matrix()
        for i, f in enumerate(frames):
            fi = int(f['frame'])
            saved = self._fit_cache.get(fi)
            if saved is None:
                C.fit_one(frames, i, f, None)
                # with clutter removal on, a still radar mostly sees movers
                if f['imu_still'] and C.CLUTTER_REMOVAL_ON:
                    f['fit_status'] = 'ignored_still'
                fit = f['fit_v']
                cov = f['fit_cov']
                saved = dict(status=f['fit_status'],
                             velocity=(yaw.inv().apply(fit) if fit is not None else None),
                             covariance=(Rmat.T @ cov @ Rmat if cov is not None else None),
                             inlier=f['inlier'],
                             inl_own=f['inl_own'].copy(),
                             n_pool=f['n_pool'])
                self._fit_cache[fi] = saved
            f['fit_v'] = (yaw.apply(saved['velocity'])
                          if saved['velocity'] is not None else None)
            f['fit_cov'] = (Rmat @ saved['covariance'] @ Rmat.T
                            if saved['covariance'] is not None else None)
            f['fit_status'] = ('ignored_still' if f['imu_still'] and C.CLUTTER_REMOVAL_ON
                               else saved['status'])
            f['inlier'] = saved['inlier']
            f['inl_own'] = saved['inl_own']
            f['n_pool'] = saved['n_pool']
            f['still'], f['still_override'] = f['imu_still'], False
        target_i = next((i for i, fr in enumerate(frames)
                         if fr['frame'] == target_frame_num), None)
        if target_i is None:
            return None
        target = frames[target_i]
        A0 = C.build_anchors(frames, C.FUSE_ACCEL)
        guide = C.guides_from_neighbours(frames, A0, C.FUSE_ACCEL)[target_i]
        C.fit_one(frames, target_i, target, guide)
        if target['imu_still']:
            enough = (guide is not None and target['fit_status'] == 'ok'
                      and np.hypot(guide[0], guide[1]) > C.STILL_OVERRIDE_SPEED
                      and np.hypot(*(target['fit_v'] - guide)[:2]) < C.STILL_OVERRIDE_AGREE
                      and target['inl_own'].sum() >= C.STILL_OVERRIDE_MIN_INL)
            if enough:
                target['still'], target['still_override'] = False, True
            elif C.CLUTTER_REMOVAL_ON:
                target['fit_status'] = 'ignored_still'
        C.remove_spikes(frames, C.FUSE_ACCEL)
        A1 = C.build_anchors(frames, C.FUSE_ACCEL)
        C.evaluate_curve(frames, A1, C.FUSE_ACCEL)
        oldest = min(int(f['frame']) for f in frames)
        self._fit_cache = {k: v for k, v in self._fit_cache.items() if k >= oldest}
        return frames, A1, yaw, start

    @staticmethod
    def _invalid(frame, src, reason):
        t, fnum, pts = frame
        entry = dict(t=round(t, 4), frame_num=fnum, src=src, v=None,
                     comp=[], raw=[round(float(p[3]), 3) for p in pts], ms=0.,
                     offline_status=reason)
        return frame, entry, dict(source=src, reason=reason, target=fnum)
