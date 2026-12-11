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

# same 180° mount as ego_motion.py
R_IMU_FROM_RADAR = np.diag([-1., -1., 1.])


@dataclass
class TrackerSettings:
    eps_m: float = 0.42
    min_points: int = 5
    min_distinct_frames: int = 2
    min_current_cluster_points: int = 3  # current returns, even when frames are pooled
    min_fresh_points_for_object: int = 7  # smaller clusters stay tentative
    min_strong_observations: int = 3  # strong returns from separate frames
    support_window_s: float = 0.40
    min_trajectory_points: int = 7  # trajectory-only motion needs a denser cluster
    min_trajectory_observations: int = 5
    trajectory_window_s: float = 0.45
    min_trajectory_span_s: float = 0.24
    min_trajectory_speed_m_s: float = 0.75
    min_trajectory_displacement_m: float = 0.30
    max_trajectory_residual_m: float = 0.12
    history_s: float = 0.17
    min_range_m: float = 0.45
    max_range_m: float = 8.0
    min_forward_m: float = 0.10
    max_lateral_m: float = 5.0
    max_z_abs_m: float = 3.5  # height relative to the radar
    gate_m: float = 0.80
    lost_timeout_s: float = 0.80
    confirm_hits: int = 5
    min_confirm_age_s: float = 0.16
    moving_speed_m_s: float = 0.55
    moving_radial_m_s: float = 0.50
    moving_min_age_s: float = 0.16
    moving_min_good_hits: int = 3
    min_displacement_m: float = 0.22
    # cap the Kalman speed to reject bad jumps
    maximum_plausible_speed_m_s: float = 5.0
    max_cluster_spread_m: float = 0.65  # 80th-percentile radius
    max_new_tracks_per_frame: int = 2  # cap new IDs when clutter spikes
    max_active_tracks: int = 16
    duplicate_distance_m: float = 0.30
    short_quality_gap_s: float = 0.35  # keep IDs during a short ego-motion gap
    max_radial_mad_m_s: float = 0.25  # signed Doppler agreement
    min_radial_consensus: float = 0.75
    # a new track needs enough points now and support from earlier frames
    birth_min_current_points: int = 7
    birth_min_supported_frames: int = 3
    birth_min_points_per_frame: int = 3
    # strict mode requires Doppler, which can miss sideways motion
    require_doppler_for_motion: bool = False
    # slow points fill out the shape, and motion seeds let a new track start
    hybrid_min_mover_points: int = 3
    hybrid_min_mover_fraction: float = 0.20
    hybrid_min_mover_frames: int = 2
    # optional centroid-motion check to reject glints on static objects
    require_motion_displacement: bool = False
    motion_displacement_min_m: float = 0.055
    motion_displacement_span_s: float = 0.12
    motion_displacement_max_rms_m: float = 0.14
    # use a compact single-frame cluster to hold an existing ID through a short gap
    reacquire_confirmed_tracks: bool = True
    reacquire_max_gap_s: float = 0.30
    reacquire_min_points: int = 6
    reacquire_max_spread_m: float = 0.55
    reacquire_gate_extra_m: float = 0.30
    reacquire_candidate_dedupe_m: float = 0.30
    # search near a confirmed track prediction for spatial support only
    kalman_guided_recovery: bool = True
    guided_min_current_points: int = 3
    guided_radius_floor_m: float = 0.30
    guided_radius_cap_m: float = 0.60
    guided_covariance_scale: float = 2.0
    guided_max_spread_m: float = 0.35
    guided_max_last_pooled_age_s: float = 0.40
    guided_max_consecutive: int = 4
    guided_competition_distance_m: float = 0.48
    predicted_display_s: float = 0.35
    # briefly keep a tentative track visible after two real pooled hits
    tentative_guided_recovery: bool = True
    tentative_guided_min_pooled_hits: int = 2
    tentative_guided_min_current_points: int = 2
    tentative_guided_min_motion_seeds: int = 1
    tentative_guided_radius_m: float = 0.48
    tentative_guided_max_spread_m: float = 0.28
    tentative_guided_max_gap_s: float = 0.14
    tentative_guided_max_pooled_age_s: float = 0.22
    tentative_guided_max_consecutive: int = 2
    tentative_guided_competition_distance_m: float = 0.50

    @classmethod
    def compensated_movers(cls, strict=False):
        """Post-compensation Doppler movers only: much sparser than raw clouds.

        Birth/confirmation are still multi-frame. Pre-filtering is NOT proof
        that each remaining point is a real object.
        """
        c = cls(min_points=4, min_distinct_frames=2,
                min_forward_m=0.0, max_lateral_m=10.0,
                min_current_cluster_points=2,
                min_fresh_points_for_object=3,
                min_strong_observations=3,
                history_s=0.22, support_window_s=0.48,
                birth_min_current_points=3,
                birth_min_supported_frames=2,
                birth_min_points_per_frame=2,
                min_trajectory_points=99,
                require_doppler_for_motion=True)
        if strict:
            c.min_points = 6
            c.min_distinct_frames = 3
            c.min_current_cluster_points = 3
            c.min_fresh_points_for_object = 4
            c.min_strong_observations = 4
            c.birth_min_current_points = 4
            c.birth_min_supported_frames = 3
            c.birth_min_points_per_frame = 3
        return c

    @classmethod
    def strict_lab(cls):
        """High-specificity experimental preset, NOT a validated dog detector."""
        return cls(min_points=12, min_distinct_frames=3,
                   min_current_cluster_points=6,
                   min_fresh_points_for_object=12,
                   min_strong_observations=4,
                   support_window_s=0.45,
                   min_trajectory_points=12,
                   birth_min_current_points=12,
                   birth_min_supported_frames=3,
                   birth_min_points_per_frame=6,
                   require_doppler_for_motion=True)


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
        self.obs = deque(maxlen=35)  # time, position, quality, signed Doppler, current points
        self.obs.append((t, np.asarray(z).copy(), candidate['good'], candidate['radial'], candidate['current_points']))
        self.support = candidate['count']
        self.current_points = candidate['current_points']
        self.support_frames = candidate['frames']
        self.radial = candidate['radial']
        self.current_point_indices = candidate['point_indices']
        self.confirmed = False
        self.missed_updates = 0
        self.last_association = 'birth'
        self.last_pooled_t = t
        self.guided_streak = 0

    def predict(self, t):
        dt = max(0.0, min(t - self.t, 0.25))
        if dt <= 0:
            return
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        # white acceleration model, about 2 m/s²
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
        # give spread-out clusters more measurement noise
        R = np.eye(3) * (0.12**2 + min(candidate['spread'], 1.0)**2 / 3)
        innov = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.P = (np.eye(6) - K @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        self.last_t = t
        self.missed_updates = 0
        if candidate.get('tentative_guided_only'):
            self.last_association = 'tentative_guided'
            self.guided_streak += 1
        elif candidate.get('guided_only'):
            self.last_association = 'kalman_guided'
            self.guided_streak += 1
        elif candidate.get('recovery_only'):
            self.last_association = 'reacquired'
            self.guided_streak = 0
        else:
            self.last_association = 'pooled'
            self.last_pooled_t = t
            self.guided_streak = 0
        # tentative recovery updates the geometry only
        if not candidate.get('tentative_guided_only'):
            self.hits += 1
            self.good_hits += int(candidate['good'])
        self.obs.append((t, z.copy(), False, float('nan'), 0)
                        if candidate.get('tentative_guided_only') else
                        (t, z.copy(), candidate['good'], candidate['radial'], candidate['current_points']))
        self.support = candidate['count']
        self.current_points = candidate['current_points']
        self.support_frames = candidate['frames']
        self.radial = candidate['radial']
        self.current_point_indices = candidate['point_indices']
        strong = [o for o in self.obs if t - o[0] <= settings.support_window_s
                  and o[4] >= settings.min_fresh_points_for_object]
        # confirmation takes a real pooled measurement
        if not candidate.get('recovery_only'):
            self.confirmed = self.confirmed or (self.hits >= settings.confirm_hits and
                              t - self.first_t >= settings.min_confirm_age_s and
                              len(strong) >= settings.min_strong_observations)

    def reset_motion_evidence(self):
        """Keep identity, but never reuse old radial readings after an ego outage."""
        # keep the ID through the gap and clear the old Doppler votes
        self.obs = deque(((stamp, pos, False, float('nan'), count)
                          for stamp, pos, _good, _rv, count in self.obs),
                         maxlen=self.obs.maxlen)
        self.radial = float('nan')
        self.current_points = 0
        self.current_point_indices = []

    def match_cost(self, candidate, settings):
        """Uncertainty-gated association; reject impossible jumps before Hungarian."""
        delta = candidate['pos'] - self.x[:3]
        dist = float(np.linalg.norm(delta))
        # fallback matches need a recent confirmed track
        is_recovery = bool(candidate.get('recovery_only', False))
        tentative_roi = bool(candidate.get('tentative_guided_only', False))
        age_since_match = max(0.0, self.t - self.last_t)
        if tentative_roi:
            if (self.confirmed or self.hits < settings.tentative_guided_min_pooled_hits or
                    age_since_match > settings.tentative_guided_max_gap_s or
                    self.t - self.last_pooled_t > settings.tentative_guided_max_pooled_age_s):
                return 1e6
        elif is_recovery and (not self.confirmed or
                              age_since_match > settings.reacquire_max_gap_s):
            return 1e6
        # give a coasting track a little more room, with a hard cap
        gate = min(settings.gate_m, settings.tentative_guided_radius_m) if tentative_roi else settings.gate_m
        if (self.confirmed and age_since_match <= settings.reacquire_max_gap_s and
                self.missed_updates >= 2):
            gate += settings.reacquire_gate_extra_m
        if dist > gate:
            return 1e6
        measurement_var = 0.12**2 + min(candidate['spread'], 1.0)**2 / 3
        S = self.P[:3, :3] + np.eye(3) * measurement_var
        try:
            md2 = float(delta @ np.linalg.solve(S, delta))
        except np.linalg.LinAlgError:
            return 1e6
        max_md2 = (16.0 if self.confirmed and age_since_match <=
                   settings.reacquire_max_gap_s and self.missed_updates >= 2
                   else 12.0)
        if md2 > (9.0 if tentative_roi else max_md2):
            return 1e6
        radial_penalty = 0.0
        if (math.isfinite(self.radial) and math.isfinite(candidate['radial'])
                and candidate['good']):
            diff = abs(self.radial - candidate['radial'])
            if diff > 1.2:
                return 1e6
            radial_penalty = 0.25 * diff
        return math.sqrt(md2) + radial_penalty + (0.4 if is_recovery else 0.0)

    def get_state(self, t, settings, radar_world_position=None):
        age = t - self.first_t
        speed = float(np.linalg.norm(self.x[3:]))
        supported = [o for o in self.obs
                     if t - o[0] <= settings.support_window_s
                     and o[4] >= settings.min_fresh_points_for_object]
        radial_recent = [o for o in supported if o[2] and math.isfinite(o[3])]
        rv = np.asarray([o[3] for o in radial_recent], dtype=float)
        median_radial = float(np.median(rv)) if len(rv) else 0.0
        sign_consensus = (float(np.mean(np.sign(rv) == np.sign(median_radial)))
                          if len(rv) and median_radial != 0 else 0.0)
        radial_ok = (len(radial_recent) >= settings.moving_min_good_hits and
                     abs(median_radial) >= settings.moving_radial_m_s and
                     sign_consensus >= settings.min_radial_consensus)
        # fit the measured centroids so noisy jumps do not turn into motion evidence
        trajectory = [o for o in self.obs if
                      t - o[0] <= settings.trajectory_window_s and o[2]
                      and o[4] >= settings.min_trajectory_points]
        linear_rms = None
        trajectory_ok = False
        if len(trajectory) >= settings.min_trajectory_observations:
            ts = np.asarray([o[0] for o in trajectory], dtype=float)
            xy = np.asarray([o[1][:2] for o in trajectory], dtype=float)
            span = float(ts[-1] - ts[0])
            if span >= settings.min_trajectory_span_s:
                A = np.column_stack((ts - ts.mean(), np.ones(len(ts))))
                slope, offset = np.linalg.lstsq(A, xy, rcond=None)[0]
                v_fit = float(np.linalg.norm(slope))
                linear_rms = float(np.sqrt(np.mean(np.sum((xy - A @
                                                 np.stack((slope,offset)))**2, axis=1))))
                disp = float(np.linalg.norm(xy[-1]-xy[0]))
                trajectory_ok = (disp >= settings.min_trajectory_displacement_m
                                 and v_fit >= settings.min_trajectory_speed_m_s
                                 and linear_rms <= settings.max_trajectory_residual_m)
        # check whether measured centroids move in the direction Doppler suggests
        motion_displacement_ok = True
        motion_displacement_m = None
        motion_rms_m = None
        if settings.require_motion_displacement:
            # only use motion evidence from after the last quality gap
            motion_obs = [o for o in radial_recent
                          if t - o[0] <= settings.trajectory_window_s]
            motion_displacement_ok = False
            if len(motion_obs) >= 3 and radar_world_position is not None:
                t_obs = np.asarray([o[0] for o in motion_obs], float)
                p_obs = np.asarray([o[1] for o in motion_obs], float)
                span = float(t_obs[-1] - t_obs[0])
                if span >= settings.motion_displacement_span_s:
                    time_x = t_obs - t_obs.mean()
                    fit = np.column_stack([time_x, np.ones(len(time_x))])
                    slopes, _ = np.linalg.lstsq(fit, p_obs, rcond=None)[:2]
                    residual = p_obs - fit @ slopes
                    motion_rms_m = float(np.sqrt(np.mean(np.sum(residual**2,axis=1))))
                    dp = p_obs[-1] - p_obs[0]
                    motion_displacement_m = float(np.linalg.norm(dp))
                    direction = p_obs[-1] - np.asarray(radar_world_position, float)
                    norm = float(np.linalg.norm(direction))
                    measured_radial = float(dp @ direction / norm) if norm > 0.1 else 0.0
                    motion_displacement_ok = (
                        motion_displacement_m >= settings.motion_displacement_min_m and
                        motion_rms_m <= settings.motion_displacement_max_rms_m and
                        abs(measured_radial) >= 0.025 and
                        np.sign(measured_radial) == np.sign(median_radial))
            radial_ok = radial_ok and motion_displacement_ok
        movement_method = ('doppler' if radial_ok else
                           'trajectory' if (trajectory_ok and not settings.require_doppler_for_motion)
                           else 'none')
        # recovered points keep the track visible without adding a motion vote
        has_fresh_motion = (bool(self.obs) and self.obs[-1][2] and
                            self.last_association not in ('reacquired', 'kalman_guided',
                                                          'tentative_guided'))
        movement = (self.confirmed and has_fresh_motion and
                    age >= settings.moving_min_age_s
                    and t - self.last_t < 0.10
                    and self.current_points >= settings.min_fresh_points_for_object
                    and len(supported) >= settings.min_strong_observations
                    and speed <= settings.maximum_plausible_speed_m_s
                    and movement_method != 'none')
        # candidate means tentative, and an object can still be stationary
        support_strong = len(supported) >= settings.min_strong_observations
        status = ('moving' if movement else 'object' if self.confirmed and support_strong
                  else 'weak' if self.confirmed else 'candidate')
        return dict(id=self.id, status=status, confirmed=self.confirmed,
                    x_m=round(float(self.x[0]), 3), y_m=round(float(self.x[1]), 3),
                    z_m=round(float(self.x[2]), 3), speed_m_s=round(speed, 3),
                    radial_m_s=round(float(self.radial), 3) if math.isfinite(self.radial) else None,
                    hits=self.hits, good_hits=self.good_hits, points=self.support,
                    current_points=self.current_points,
                    supporting_frames=self.support_frames, age_s=round(age, 3),
                    recent_strong_observations=len(supported),
                    support_quality=('strong' if support_strong else 'weak'),
                    movement_method=movement_method if movement else 'none',
                    motion_displacement_ok=bool(motion_displacement_ok),
                    motion_displacement_m=(round(motion_displacement_m, 3)
                        if motion_displacement_m is not None else None),
                    motion_displacement_rms_m=(round(motion_rms_m, 3)
                        if motion_rms_m is not None else None),
                    trajectory_rms_m=(round(linear_rms, 3) if linear_rms is not None else None),
                    measurement_age_s=round(t - self.last_t, 3),
                    association_kind=(self.last_association if abs(t - self.last_t) < 1e-6
                                      else 'prediction'),
                    guided_recovery_streak=self.guided_streak,
                    predicted_uncertainty_m=round(float(np.sqrt(max(0.0,
                        np.linalg.eigvalsh(self.P[:3, :3])[-1]))), 3))


class WorldObjectTracker:
    """Online tracker. Do not use detection labels as a safety guarantee."""
    def __init__(self, settings=None, assume_stationary=False):
        self.cfg = settings or TrackerSettings()
        self.assume_stationary = assume_stationary
        self.tracks: list[Track] = []
        self.next_id = 1
        self.history = deque()  # time, frame, world XYZ, corrected Doppler
        self.pos_world = np.zeros(3)
        self.last_t = None
        self.last_pose_ok = False
        self.frames = 0
        self.last_quality = 'none'
        self.yaw_align = None
        self.was_quality = None
        self.reset_count = 0
        self.last_reset = None
        self.quality_gap_start = None
        self.quality_gaps = 0
        self.duplicate_merges = 0
        self.candidates_rejected = 0

    def update(self, t: float, frame_num: int, points,
               quat=None, ego_velocity=None, ego_source='none', *,
               point_indices=None, doppler_already_compensated=False,
               motion_seed_indices=None, motion_gate_birth=False):
        """Return JSON-friendly confirmed and tentative tracks for one radar frame.

        When doppler_already_compensated=True, points[:,3] IS corrected
        radial velocity; the tracker only rotates/translates their positions.
        point_indices maps filtered points back to original radar point indices.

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
        quality = self.assume_stationary or ego_source in ('radar', 'still', 'interp')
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
        # keep predictions through a short ego gap, then reset the world position
        if not quality:
            if self.quality_gap_start is None:
                self.quality_gap_start = t
                self.quality_gaps += 1
                self.history.clear()
                for tr in self.tracks:
                    tr.reset_motion_evidence()
        elif self.quality_gap_start is not None:
            if t - self.quality_gap_start > cfg.short_quality_gap_s:
                self.tracks.clear()
                self.history.clear()
                self.reset_count += 1
                self.last_reset = f'extended unverified ego-motion gap at frame {frame_num}'
            self.quality_gap_start = None
        self.was_quality = quality
        if quality:
            self.pos_world += (self.yaw_align.apply(v) if self.yaw_align is not None else v) * dt
        xyz = np.asarray([p[:3] for p in points], float).reshape(-1, 3)
        dop = np.asarray([p[3] for p in points], float)
        if point_indices is None:
            original_indices = np.arange(len(points), dtype=int)
        else:
            original_indices = np.asarray(point_indices, dtype=int)
            if len(original_indices) != len(points):
                raise ValueError('point_indices must match the filtered points')
        # keep raw frame indices so seeds and plotted points still line up
        if motion_gate_birth and motion_seed_indices is None:
            raise ValueError('hybrid motion gate requires motion_seed_indices')
        seed_index_set = set(int(i) for i in motion_seed_indices) if motion_seed_indices is not None else None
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
            # raw clusters stay visible when ego compensation drops out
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
            # skip ego correction when the caller already applied it
            residual = (dop.copy() if doppler_already_compensated else dop + uw @ vv) \
                if quality else np.full(len(dop), np.nan)
        else:
            residual = np.zeros(0)
        # world tracks need trusted ego motion
        if quality:
            moving_mask = (np.isin(original_indices, list(seed_index_set))
                           if seed_index_set is not None else
                           np.ones(len(original_indices), dtype=bool))
            self.history.append((t, frame_num, xyz, residual, original_indices, moving_mask))
        while self.history and t - self.history[0][0] > cfg.history_s:
            self.history.popleft()
        for tr in self.tracks:
            tr.predict(t)
            tr.missed_updates += 1
        candidates = []
        if quality and self.history:
            P = np.vstack([a[2] for a in self.history])
            D = np.concatenate([a[3] for a in self.history])
            frame_ids = np.concatenate([np.full(len(a[2]), a[1], dtype=int) for a in self.history])
            point_ids = np.concatenate([a[4] for a in self.history])
            moving_flags = np.concatenate([a[5] for a in self.history])
            for ids in clusters_dbscan(P, cfg.eps_m, cfg.min_points):
                distinct = len(np.unique(frame_ids[ids]))
                current_mask = frame_ids[ids] == frame_num
                current_indices = sorted(point_ids[ids][current_mask].tolist())
                current_points = len(current_indices)
                if distinct < cfg.min_distinct_frames or current_points < cfg.min_current_cluster_points:
                    continue
                # new IDs need several frames with more than a single glint
                _, per_frame_counts = np.unique(frame_ids[ids], return_counts=True)
                supported_birth_frames = int(np.count_nonzero(
                    per_frame_counts >= cfg.birth_min_points_per_frame))
                # use the current centroid so older points do not pull it back
                current = P[ids][current_mask]
                c = np.median(current, axis=0)
                radii = np.linalg.norm(P[ids] - c, axis=1)
                spread = float(np.percentile(radii, 80))
                if spread > cfg.max_cluster_spread_m:
                    self.candidates_rejected += 1
                    continue
                # use all points for shape, and only motion seeds for Doppler
                group_seed_flags = moving_flags[ids]
                current_seed_flags = group_seed_flags[current_mask]
                n_seeds = int(current_seed_flags.sum())
                seed_fraction = n_seeds / max(1, current_points)
                _, seed_counts = np.unique(frame_ids[ids][group_seed_flags], return_counts=True)
                # look for multiple seeds across frames
                motion_frame_count = int(np.count_nonzero(
                    seed_counts >= cfg.hybrid_min_mover_points))
                motion_birth_ok = (not motion_gate_birth or
                    (n_seeds >= cfg.hybrid_min_mover_points and
                     seed_fraction >= cfg.hybrid_min_mover_fraction and
                     motion_frame_count >= cfg.hybrid_min_mover_frames))
                dc = D[ids][current_mask][current_seed_flags]
                dc = dc[np.isfinite(dc)]
                radial = float(np.median(dc)) if len(dc) else float('nan')
                if len(dc) >= 2:
                    mad = float(np.median(np.abs(dc - radial)))
                    nontrivial = dc[np.abs(dc) > 0.18]
                    sign_fraction = (float(np.mean(np.sign(nontrivial) == np.sign(radial)))
                                     if len(nontrivial) else 1.0)
                else:
                    mad, sign_fraction = float('inf'), 0.0
                motion_good = (len(dc) >= 2 and mad <= cfg.max_radial_mad_m_s
                               and sign_fraction >= cfg.min_radial_consensus)
                candidates.append(dict(pos=c, count=len(ids), frames=distinct,
                                       current_points=current_points,
                                       birth_ok=(current_points >= cfg.birth_min_current_points
                                                 and supported_birth_frames >= cfg.birth_min_supported_frames
                                                 and motion_birth_ok
                                                 and (not motion_gate_birth or motion_good)),
                                       point_indices=current_indices, spread=spread,
                                       mover_points=n_seeds, mover_fraction=round(seed_fraction, 3),
                                       mover_frames=motion_frame_count,
                                       good=bool(motion_good), radial=radial))
        # use a compact current cluster to keep an existing ID, without motion evidence
        recovery_candidates = 0
        if (quality and cfg.reacquire_confirmed_tracks and self.tracks and
                len(xyz) >= cfg.reacquire_min_points):
            for ids in clusters_dbscan(
                    xyz, cfg.eps_m, max(cfg.min_points, cfg.reacquire_min_points)):
                if len(ids) < cfg.reacquire_min_points:
                    continue
                center = np.median(xyz[ids], axis=0)
                spread = float(np.percentile(
                    np.linalg.norm(xyz[ids] - center, axis=1), 80))
                if spread > cfg.reacquire_max_spread_m:
                    continue
                # skip the fallback when the pooled cluster already covers it
                if any(np.linalg.norm(center - ob['pos']) <=
                       cfg.reacquire_candidate_dedupe_m for ob in candidates):
                    continue
                if not any(tr.confirmed and 0 <= t - tr.last_t <= cfg.reacquire_max_gap_s
                           and np.linalg.norm(tr.x[:3] - center) <=
                           cfg.gate_m + cfg.reacquire_gate_extra_m
                           for tr in self.tracks):
                    continue
                candidates.append(dict(pos=center, count=len(ids), frames=1,
                                       current_points=len(ids), birth_ok=False,
                                       point_indices=sorted(original_indices[ids].tolist()),
                                       spread=spread, mover_points=0,
                                       mover_fraction=0.0, mover_frames=0,
                                       good=False, radial=float('nan'),
                                       recovery_only=True))
                recovery_candidates += 1
        # give the strongest pooled clusters the available track slots first
        candidates.sort(key=lambda a: (-a['current_points'], -a['frames'], -a['count']))
        matched_obs = set()
        matches_pooled = 0
        matches_recovered = 0
        gated_pairs = 0
        track_count_preassignment = len(self.tracks)
        if self.tracks and candidates:
            cost = np.asarray([[tr.match_cost(ob, cfg) for ob in candidates]
                               for tr in self.tracks])
            gated_pairs = int(np.count_nonzero(cost >= 1e5))
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] < 1e5:
                    self.tracks[i].correct(candidates[j], t, cfg)
                    matched_obs.add(j)
                    if candidates[j].get('recovery_only'):
                        matches_recovered += 1
                    else:
                        matches_pooled += 1
        # try a tight Kalman search for unmatched confirmed tracks with a recent pooled hit
        # use unclaimed current points for spatial support only
        guided_attempts = guided_matches = guided_rejections = 0
        claimed = set()
        if (quality and cfg.reacquire_confirmed_tracks and
                cfg.kalman_guided_recovery and len(xyz)):
            for tr in self.tracks:
                if abs(t - tr.last_t) < 1e-6:
                    claimed.update(int(j) for j in tr.current_point_indices)
            order = sorted((tr for tr in self.tracks if tr.confirmed and
                            abs(t - tr.last_t) > 1e-6),
                           key=lambda tr: (-tr.hits, tr.id))
            for tr in order:
                gap = t - tr.last_t
                pooled_age = t - tr.last_pooled_t
                if not (0 <= gap <= cfg.reacquire_max_gap_s and
                        0 <= pooled_age <= cfg.guided_max_last_pooled_age_s and
                        tr.guided_streak < cfg.guided_max_consecutive):
                    continue
                guided_attempts += 1
                # grow the search with prediction uncertainty, up to a cap
                eig = np.linalg.eigvalsh(tr.P[:3, :3])
                sigma = float(np.sqrt(max(0.0, eig[-1])))
                radius = min(cfg.guided_radius_cap_m,
                             max(cfg.guided_radius_floor_m,
                                 cfg.guided_covariance_scale * sigma))
                distances = np.linalg.norm(xyz - tr.x[:3], axis=1)
                ids = np.flatnonzero(distances <= radius)
                ids = np.asarray([j for j in ids if int(original_indices[j]) not in claimed], dtype=int)
                if len(ids) < cfg.guided_min_current_points:
                    guided_rejections += 1
                    continue
                # trim distant points so walls do not pull the centroid
                center = np.median(xyz[ids], axis=0)
                local_dist = np.linalg.norm(xyz[ids] - center, axis=1)
                ids = ids[local_dist <= cfg.guided_max_spread_m]
                if len(ids) < cfg.guided_min_current_points:
                    guided_rejections += 1
                    continue
                center = np.median(xyz[ids], axis=0)
                spread = float(np.percentile(np.linalg.norm(xyz[ids] - center, axis=1), 80))
                # leave ambiguous points for normal matching when tracks cross
                if any(other.id != tr.id and other.confirmed and
                       np.linalg.norm(other.x[:3] - center) < cfg.guided_competition_distance_m
                       for other in self.tracks):
                    guided_rejections += 1
                    continue
                ob = dict(pos=center, count=int(len(ids)), frames=1,
                          current_points=int(len(ids)), birth_ok=False,
                          point_indices=sorted(int(j) for j in original_indices[ids]),
                          spread=spread, mover_points=0, mover_fraction=0.0,
                          mover_frames=0, good=False, radial=float('nan'),
                          recovery_only=True, guided_only=True)
                if tr.match_cost(ob, cfg) >= 1e5:
                    guided_rejections += 1
                    continue
                tr.correct(ob, t, cfg)
                claimed.update(ob['point_indices'])
                guided_matches += 1
        # try to hold a tentative ID with current points and at least one motion seed
        # this adds no hits or motion votes
        tentative_attempts = tentative_matches = tentative_rejections = 0
        if (quality and cfg.kalman_guided_recovery and
                cfg.tentative_guided_recovery and len(xyz) and
                seed_index_set is not None):
            pending = sorted((tr for tr in self.tracks if not tr.confirmed and
                              abs(t - tr.last_t) > 1e-6 and
                              tr.hits >= cfg.tentative_guided_min_pooled_hits and
                              tr.guided_streak < cfg.tentative_guided_max_consecutive and
                              0 <= t - tr.last_t <= cfg.tentative_guided_max_gap_s and
                              0 <= t - tr.last_pooled_t <= cfg.tentative_guided_max_pooled_age_s),
                             key=lambda tr: (-tr.hits, tr.id))
            for tr in pending:
                tentative_attempts += 1
                distances = np.linalg.norm(xyz - tr.x[:3], axis=1)
                ids = np.flatnonzero(distances <= cfg.tentative_guided_radius_m)
                ids = np.asarray([j for j in ids if int(original_indices[j]) not in claimed], dtype=int)
                if len(ids) < cfg.tentative_guided_min_current_points:
                    tentative_rejections += 1
                    continue
                center = np.median(xyz[ids], axis=0)
                local = np.linalg.norm(xyz[ids] - center, axis=1)
                ids = ids[local <= cfg.tentative_guided_max_spread_m]
                if len(ids) < cfg.tentative_guided_min_current_points:
                    tentative_rejections += 1
                    continue
                n_seeds = sum(int(original_indices[j]) in seed_index_set for j in ids)
                if n_seeds < cfg.tentative_guided_min_motion_seeds:
                    tentative_rejections += 1
                    continue
                center = np.median(xyz[ids], axis=0)
                if any(other.id != tr.id and
                       np.linalg.norm(other.x[:3] - center) < cfg.tentative_guided_competition_distance_m
                       for other in self.tracks):
                    tentative_rejections += 1
                    continue
                ob = dict(pos=center, count=int(len(ids)), frames=1,
                          current_points=int(len(ids)), birth_ok=False,
                          point_indices=sorted(int(original_indices[j]) for j in ids),
                          spread=float(np.percentile(np.linalg.norm(xyz[ids]-center,axis=1),80)),
                          mover_points=n_seeds, mover_fraction=n_seeds/len(ids),
                          mover_frames=1,good=False,radial=float('nan'),
                          recovery_only=True,tentative_guided_only=True)
                if tr.match_cost(ob, cfg) >= 1e5:
                    tentative_rejections += 1
                    continue
                tr.correct(ob, t, cfg)
                claimed.update(ob['point_indices'])
                tentative_matches += 1
        births = 0
        for j, ob in enumerate(candidates):
            if j in matched_obs or births >= cfg.max_new_tracks_per_frame:
                continue
            if (ob.get('recovery_only') or not ob['birth_ok'] or
                    any(int(idx) in claimed for idx in ob['point_indices'])):
                # leave the weak cluster in the raw view
                continue
            if len(self.tracks) >= cfg.max_active_tracks:
                break
            # avoid starting multiple IDs on the same target
            if any(np.linalg.norm(tr.x[:3] - ob['pos']) < cfg.duplicate_distance_m
                   for tr in self.tracks):
                continue
            self.tracks.append(Track(self.next_id, ob['pos'], t, ob))
            self.next_id += 1
            births += 1
        self.tracks = [tr for tr in self.tracks if t - tr.last_t <= cfg.lost_timeout_s]
        # merge duplicate tracks and keep the longer confirmed ID
        merged = []
        for tr in sorted(self.tracks, key=lambda a: (-int(a.confirmed), -a.hits, a.id)):
            already = any(
                np.linalg.norm(tr.x[:3] - keep.x[:3]) < cfg.duplicate_distance_m
                and np.linalg.norm(tr.x[3:] - keep.x[3:]) < 0.50
                and (not (math.isfinite(tr.radial) and math.isfinite(keep.radial))
                     or abs(tr.radial - keep.radial) < 0.40)
                for keep in merged)
            if already:
                self.duplicate_merges += 1
            else:
                merged.append(tr)
        self.tracks = merged
        # draw coasting tracks for debugging
        out = []
        for tr in self.tracks:
            state = tr.get_state(t, cfg, radar_world_position=self.pos_world)
            if abs(t - tr.last_t) > 1e-6:
                state['status'] = 'coasting'
                state['current_points'] = 0
            rel = tr.x[:3] - self.pos_world
            if rot is not None:
                rel = rot.inv().apply(rel)
            # expose only the indices from this frame
            state['current_point_indices'] = (list(tr.current_point_indices)
                                              if abs(t - tr.last_t) < 1e-6 else [])
            # draw real weak returns and show coasting predictions as markers
            fresh = bool(state['current_point_indices'])
            if not state['confirmed'] and fresh:
                # show real returns from tentative tracks in their own layer
                state['display_state'] = 'tentative_fresh'
            elif state['confirmed'] and fresh:
                state['display_state'] = ('fresh_weak' if
                    state['association_kind'] in ('reacquired', 'kalman_guided') or
                    state['status'] not in ('object', 'moving') else 'fresh_supported')
            elif (state['confirmed'] and not fresh and
                  state['measurement_age_s'] <= cfg.predicted_display_s):
                state['display_state'] = 'predicted_only'
            else:
                state['display_state'] = 'hidden'
            state.update(lateral_m=round(float(rel[0]), 3),
                         forward_m=round(float(rel[1]), 3),
                         radar_z_m=round(float(rel[2]), 3),
                         distance_m=round(float(np.linalg.norm(rel)), 3),
                         in_front=bool(rel[1] >= cfg.min_forward_m and
                                       np.linalg.norm(rel) <= cfg.max_range_m))
            # ground motion needs usable ego compensation
            if not quality and not self.assume_stationary and state['status'] != 'coasting':
                state['status'] = 'motion_unverified' if state['confirmed'] else 'candidate'
            out.append(state)
        return dict(frame_num=frame_num, quality=self.last_quality,
                    debug_candidates=[dict(point_indices=[int(i) for i in ob['point_indices']],
                         pooled_points=int(ob['count']), current_points=int(ob['current_points']),
                         supporting_frames=int(ob['frames']), birth_ok=bool(ob['birth_ok']),
                         recovery_only=bool(ob.get('recovery_only', False)),
                         mover_points=int(ob['mover_points']),
                         mover_fraction=float(ob['mover_fraction']),
                         mover_frames=int(ob['mover_frames']),
                         motion_good=bool(ob['good'])) for ob in candidates],
                    raw_cluster_count=len(debug_clusters), raw_clusters=debug_clusters,
                    visible_track_count=len(out),
                    track_reset_count=self.reset_count, last_track_reset=self.last_reset,
                    ego_quality_gaps=self.quality_gaps, duplicate_merges=self.duplicate_merges,
                    rejected_clusters=self.candidates_rejected,
                    min_object_range_m=cfg.min_range_m,
                    assignment_diagnostics=dict(pooled_matches=matches_pooled,
                        recovery_matches=matches_recovered,
                        guided_matches=guided_matches,
                        guided_attempts=guided_attempts,
                        guided_rejections=guided_rejections,
                        tentative_guided_matches=tentative_matches,
                        tentative_guided_attempts=tentative_attempts,
                        tentative_guided_rejections=tentative_rejections,
                        fallback_candidates=recovery_candidates,
                        gated_pairs=gated_pairs,
                        unmatched_existing_tracks=(track_count_preassignment -
                                                   matches_pooled - matches_recovered - guided_matches - tentative_matches)),
                    object_count=sum(bool(tr['confirmed'] and tr['current_point_indices']
                                     and tr['distance_m'] >= cfg.min_range_m) for tr in out),
                    coasting_count=sum(t['status'] == 'coasting' for t in out),
                    moving_count=sum(t['status'] == 'moving' for t in out),
                    tracks=out)
