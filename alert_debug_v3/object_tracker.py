"""Lightweight radar point-cloud object tracker (DBSCAN + Hungarian + Kalman).

A *candidate* is a persistent spatial cluster, NOT a dog classification.
A *moving* label requires independent motion evidence AND reliable ego estimates.
Inputs are radar [x,y,z,doppler,snr,...] and a time-aligned IMU quaternion and
radar-ego velocity in IMU world coordinates. The radar and IMU must be rigidly
attached. Clustering is from the point cloud, independent of TI GTRACK outputs.

The default thresholds are engineering STARTING VALUES, not validated dog metrics.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# Confirm against your actual sensor mounting; matches uploaded compensate.py.
R_IMU_FROM_RADAR = np.diag([-1., -1., 1.])


@dataclass
class TrackerSettings:
    eps_m: float = 0.50
    min_points: int = 4
    min_distinct_frames: int = 2
    min_current_cluster_points: int = 2  # pooled singleton returns are not object candidates
    history_s: float = 0.17
    min_range_m: float = 0.45
    max_range_m: float = 8.0
    min_forward_m: float = 0.10
    max_lateral_m: float = 5.0
    max_z_abs_m: float = 3.5      # relative to RADAR, not floor
    gate_m: float = 1.00
    lost_timeout_s: float = 0.55
    confirm_hits: int = 3
    min_confirm_age_s: float = 0.11
    moving_speed_m_s: float = 0.55
    moving_radial_m_s: float = 0.50
    moving_min_age_s: float = 0.16
    moving_min_good_hits: int = 3
    min_displacement_m: float = 0.22
    # Maximum safe speed allowed in our Kalman model; very high speeds are likely artifacts.
    maximum_plausible_speed_m_s: float = 5.0


def clusters_dbscan(points: np.ndarray, eps: float, min_samples: int) -> list[np.ndarray]:
    """Small DBSCAN implementation using scipy cKDTree; no sklearn dependency."""
    if len(points) < min_samples:
        return []
    neighbors = cKDTree(points).query_ball_point(points, eps)
    is_core = [len(n) >= min_samples for n in neighbors]
    visited = np.zeros(len(points), dtype=bool)
    assigned = np.zeros(len(points), dtype=bool)
    result = []
    for start in range(len(points)):
        if visited[start] or not is_core[start]:
            continue
        stack = [start]
        members = []
        while stack:
            j = stack.pop()
            if visited[j]:
                continue
            visited[j] = True
            if not assigned[j]:
                assigned[j] = True
                members.append(j)
            if is_core[j]:
                for k in neighbors[j]:
                    if not visited[k]:
                        stack.append(k)
                    elif not assigned[k]:
                        assigned[k] = True
                        members.append(k)
        if len(members) >= min_samples:
            result.append(np.asarray(members, dtype=int))
    return result


class Track:
    def __init__(self, tid, z, t, candidate):
        self.id = tid
        self.x = np.zeros(6)
        self.x[:3] = z
        self.P = np.diag([0.15, 0.15, 0.15, 2., 2., 2.])
        self.first_t = self.last_t = t
        self.t = t
        self.hits = 1
        self.good_hits = int(candidate['good'])
        self.obs = deque(maxlen=35)  # (t, position, good, signed radial residual)
        self.obs.append((t, np.asarray(z).copy(), candidate['good'], candidate['radial']))
        self.support = candidate['count']
        self.current_points = candidate['current_points']
        self.support_frames = candidate['frames']
        self.radial = candidate['radial']
        self.current_point_indices = candidate['point_indices']
        self.confirmed = False

    def predict(self, t):
        dt = max(0.0, min(t - self.t, 0.25))
        if dt <= 0:
            return
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        # Continuous white acceleration process model, sigma_a ~= 2.0 m/s².
        q = 4.0
        Q = np.zeros((6, 6))
        Q[:3, :3] = np.eye(3) * dt**4 / 4 * q
        Q[:3, 3:] = np.eye(3) * dt**3 / 2 * q
        Q[3:, :3] = np.eye(3) * dt**3 / 2 * q
        Q[3:, 3:] = np.eye(3) * dt**2 * q
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def correct(self, candidate, t, settings):
        z = candidate['pos']
        H = np.zeros((3, 6)); H[:3, :3] = np.eye(3)
        # Measurement uncertainty grows with spatially broad clusters.
        R = np.eye(3) * (0.12**2 + min(candidate['spread'], 1.0)**2 / 3)
        innov = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(6) - K @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        self.last_t = t
        self.hits += 1
        self.good_hits += int(candidate['good'])
        self.obs.append((t, z.copy(), candidate['good'], candidate['radial']))
        self.support = candidate['count']
        self.current_points = candidate['current_points']
        self.support_frames = candidate['frames']
        self.radial = candidate['radial']
        self.current_point_indices = candidate['point_indices']
        self.confirmed = self.hits >= settings.confirm_hits and \
            t - self.first_t >= settings.min_confirm_age_s

    def get_state(self, t, settings):
        age = t - self.first_t
        speed = float(np.linalg.norm(self.x[3:]))
        recent = [o for o in self.obs if t - o[0] <= 0.55 and o[2]]
        radial_ok = len(recent) >= settings.moving_min_good_hits and \
            abs(float(np.median([o[3] for o in recent]))) >= settings.moving_radial_m_s
        displacement_ok = False
        if len(recent) >= settings.moving_min_good_hits:
            old = recent[0]
            new = recent[-1]
            dt = new[0] - old[0]
            disp = float(np.linalg.norm(new[1] - old[1]))
            displacement_ok = dt >= 0.20 and disp >= settings.min_displacement_m and \
                speed >= settings.moving_speed_m_s
        good_recent = len(recent) >= settings.moving_min_good_hits
        movement = self.confirmed and age >= settings.moving_min_age_s and good_recent and \
            speed <= settings.maximum_plausible_speed_m_s and (radial_ok or displacement_ok)
        # 'candidate' is not confirmed. 'object' may still be stationary.
        status = 'moving' if movement else 'object' if self.confirmed else 'candidate'
        return dict(id=self.id, status=status, confirmed=self.confirmed,
                    x_m=round(float(self.x[0]), 3), y_m=round(float(self.x[1]), 3),
                    z_m=round(float(self.x[2]), 3), speed_m_s=round(speed, 3),
                    radial_m_s=round(float(self.radial), 3) if math.isfinite(self.radial) else None,
                    hits=self.hits, good_hits=self.good_hits, points=self.support,
                    current_points=self.current_points,
                    supporting_frames=self.support_frames, age_s=round(age, 3),
                    measurement_age_s=round(t - self.last_t, 3))


class WorldObjectTracker:
    """Online tracker. Do not use detection labels as a safety guarantee."""
    def __init__(self, settings=None, assume_stationary=False):
        self.cfg = settings or TrackerSettings()
        self.assume_stationary = assume_stationary
        self.tracks: list[Track] = []
        self.next_id = 1
        self.history = deque()  # (t, frame_number, XYZ_world, compensated Doppler)
        self.pos_world = np.zeros(3)
        self.last_t = None
        self.last_pose_ok = False
        self.frames = 0
        self.last_quality = 'none'
        self.yaw_align = None
        self.was_quality = None
        self.reset_count = 0
        self.last_reset = None

    def update(self, t: float, frame_num: int, points,
               quat=None, ego_velocity=None, ego_source='none'):
        """Return JSON-friendly confirmed and tentative tracks for one radar frame.

        ego_velocity is sensor velocity in the IMU's world frame (m/s).
        Invalid/no motion fit => motion STATUS stays unverified for new observations.
        With --assume-stationary (only for genuinely stationary device), zero ego
        velocity may be used; never enable this on a moving leash.
        """
        cfg = self.cfg
        self.frames += 1
        t = float(t)
        dt = 0 if self.last_t is None else min(max(t - self.last_t, 0), 0.15)
        self.last_t = t
        quality = self.assume_stationary or ego_source in ('radar', 'still')
        self.last_quality = ('stationary_assumption' if self.assume_stationary else ego_source)
        v = np.asarray(ego_velocity if ego_velocity is not None else [0., 0., 0.], dtype=float)
        if v.shape != (3,) or not np.all(np.isfinite(v)):
            v = np.zeros(3); quality = False
        if self.assume_stationary:
            v = np.zeros(3)
        if np.linalg.norm(v) > cfg.maximum_plausible_speed_m_s:
            quality = False

        rot = None
        if quat is not None:
            q = np.asarray(quat, dtype=float)
            if q.shape == (4,) and np.isfinite(q).all() and abs(np.linalg.norm(q)-1.0) <= 0.1:
                rot = Rotation.from_quat(q) * Rotation.from_matrix(R_IMU_FROM_RADAR)
                if self.yaw_align is None:
                    bore = rot.apply([0.0, 1.0, 0.0])
                    angle = np.pi/2 - np.arctan2(bore[1], bore[0])
                    self.yaw_align = Rotation.from_euler('z', angle)
                rot = self.yaw_align * rot
        if rot is None and not self.assume_stationary:
            quality = False
        # Do not link measurements through a period with unknown ego translation.
        # A fresh reliable source must establish new tracks after an outage.
        if self.was_quality is not None and self.was_quality != quality:
            self.history.clear()
            self.tracks.clear()
            self.reset_count += 1
            self.last_reset = f'ego-motion confidence changed at frame {frame_num}'
        self.was_quality = quality
        if quality:
            self.pos_world += (self.yaw_align.apply(v) if self.yaw_align is not None else v) * dt
        xyz = np.asarray([p[:3] for p in points], float).reshape(-1, 3)
        dop = np.asarray([p[3] for p in points], float)
        original_indices = np.arange(len(points), dtype=int)
        debug_clusters = []
        if len(xyz):
            r = np.linalg.norm(xyz, axis=1)
            m = (np.isfinite(xyz).all(axis=1) & np.isfinite(dop) &
                 (r >= cfg.min_range_m) & (r <= cfg.max_range_m) &
                 (xyz[:, 1] >= cfg.min_forward_m) &
                 (np.abs(xyz[:, 0]) <= cfg.max_lateral_m) &
                 (np.abs(xyz[:, 2]) <= cfg.max_z_abs_m))
            xyz, dop, r = xyz[m], dop[m], r[m]
            original_indices = original_indices[m]
            # Instantaneous clustering is a *visual diagnostic*, even when ego
            # compensation is unavailable. It is never used to trigger alerts.
            for cluster in clusters_dbscan(xyz, cfg.eps_m, cfg.min_points):
                center = xyz[cluster].mean(axis=0)
                debug_clusters.append(dict(
                    x_m=round(float(center[0]), 3),
                    y_m=round(float(center[1]), 3),
                    count=len(cluster),
                    point_indices=original_indices[cluster].tolist()))
            u = xyz / r[:, None] if len(xyz) else xyz
            if rot is not None:
                uw = rot.apply(u)
                xyz = rot.apply(xyz) + self.pos_world
            else:
                uw = u
                xyz = xyz + self.pos_world
            vv = self.yaw_align.apply(v) if self.yaw_align is not None else v
            residual = dop + uw @ vv if quality else np.full(len(dop), np.nan)
        else:
            residual = np.zeros(0)
        # Do not mix measurements from different coordinate systems. World xyz is
        # only an approximation when source='none' (unknown translation).
        self.history.append((t, frame_num, xyz, residual, original_indices))
        while self.history and t - self.history[0][0] > cfg.history_s:
            self.history.popleft()
        for tr in self.tracks:
            tr.predict(t)
        candidates = []
        if self.history:
            P = np.vstack([a[2] for a in self.history])
            D = np.concatenate([a[3] for a in self.history])
            frame_ids = np.concatenate([np.full(len(a[2]), a[1], dtype=int) for a in self.history])
            point_ids = np.concatenate([a[4] for a in self.history])
            for ids in clusters_dbscan(P, cfg.eps_m, cfg.min_points):
                distinct = len(np.unique(frame_ids[ids]))
                current_mask = frame_ids[ids] == frame_num
                current_indices = point_ids[ids][current_mask].tolist()
                current_points = len(current_indices)
                if distinct < cfg.min_distinct_frames or current_points < cfg.min_current_cluster_points:
                    continue
                c = P[ids].mean(axis=0)
                radii = np.linalg.norm(P[ids] - c, axis=1)
                good = np.isfinite(D[ids])
                # Motion evidence must include a compensated point from THIS frame.
                current_good = good & (frame_ids[ids] == frame_num)
                radial = float(np.median(D[ids][good])) if good.any() else float('nan')
                candidates.append(dict(pos=c, count=len(ids), frames=distinct,
                                       current_points=current_points,
                                       point_indices=current_indices,
                                       spread=float(np.median(radii)),
                                       good=bool(current_good.sum() >= 2 and quality), radial=radial))
        if self.tracks and candidates:
            cost = np.empty((len(self.tracks), len(candidates)))
            for i, tr in enumerate(self.tracks):
                for j, ob in enumerate(candidates):
                    cost[i, j] = np.linalg.norm(tr.x[:3] - ob['pos'])
            rows, cols = linear_sum_assignment(cost)
            matched_obs = set()
            for i, j in zip(rows, cols):
                if cost[i, j] <= cfg.gate_m:
                    self.tracks[i].correct(candidates[j], t, cfg)
                    matched_obs.add(j)
            for j, ob in enumerate(candidates):
                if j not in matched_obs:
                    self.tracks.append(Track(self.next_id, ob['pos'], t, ob)); self.next_id += 1
        elif candidates:
            for ob in candidates:
                self.tracks.append(Track(self.next_id, ob['pos'], t, ob)); self.next_id += 1
        self.tracks = [tr for tr in self.tracks if t - tr.last_t <= cfg.lost_timeout_s]
        # Only display tracks updated very recently; preserve internal state across gaps.
        out = []
        for tr in self.tracks:
            if t - tr.last_t > 0.22:
                continue
            state = tr.get_state(t, cfg)
            rel = tr.x[:3] - self.pos_world
            if rot is not None:
                rel = rot.inv().apply(rel)
            # Point indices refer to the same frame's raw TLV 1020 point cloud.
            # Do NOT expose previous-frame matches as current-frame points.
            state['current_point_indices'] = (list(tr.current_point_indices)
                                              if abs(t - tr.last_t) < 1e-6 else [])
            state.update(lateral_m=round(float(rel[0]), 3),
                         forward_m=round(float(rel[1]), 3),
                         radar_z_m=round(float(rel[2]), 3),
                         distance_m=round(float(np.linalg.norm(rel)), 3),
                         in_front=bool(rel[1] >= cfg.min_forward_m and
                                       np.linalg.norm(rel) <= cfg.max_range_m))
            # Don't interpret a ground-motion classification without usable ego data.
            if not quality and not self.assume_stationary:
                state['status'] = 'motion_unverified' if state['confirmed'] else 'candidate'
            out.append(state)
        return dict(frame_num=frame_num, quality=self.last_quality,
                    raw_cluster_count=len(debug_clusters), raw_clusters=debug_clusters,
                    visible_track_count=len(out),
                    track_reset_count=self.reset_count, last_track_reset=self.last_reset,
                    object_count=sum(t['confirmed'] for t in out),
                    moving_count=sum(t['status'] == 'moving' for t in out),
                    tracks=out)
