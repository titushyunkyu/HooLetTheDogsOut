"""Run live ego compensation, independent object tracker, and binary alert policy.

The serial acquisition and BNO085 logging remain independent workers; any
tracker or alert work happens in the existing processing thread. Hardware output
is deliberately NOT connected: subscribe later to ON/OFF events or the boolean
alert_triggered rising edge when the haptic driver has been wired and tested.
"""
import csv
import math
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import live_doppler as original
from object_tracker import WorldObjectTracker
from postcomp_filter import extract_movers
from offline_window_compensation import OfflineWindowCompensator
from alert_logic import AlertDecisionEngine, AlertSettings

add_to_html = original.add_to_html
handle_api = original.handle_api


def select_final_object_points(raw_points, compensated_records, tracks, include_nonmoving=False,
                               include_tentative=False):
    """Return same-frame points owned by fresh confirmed tracks (unless explicit
    include_tentative=True for the separate, non-alert candidate overlay).

    This is a visualization filter, not an extra detection or alert algorithm.
    Indexes must come from the original radar frame, preserved by the
    post-compensated mover adapter and tracker.
    """
    comp_by_index = {r['point_index']: r['doppler_comp_m_s'] for r in compensated_records
                     if include_nonmoving or r.get('is_mover')}
    accepted = []
    owned = set()
    for tr in tracks:
        # A weak CONFIRMED track with REAL same-frame points belongs in the
        # visualizer, even though it is NOT a verified moving target.
        if not tr.get('confirmed') and not (include_tentative and
                tr.get('display_state') == 'tentative_fresh'):
            continue
        if float(tr.get('measurement_age_s', 99)) > 0.001:
            continue
        for idx in tr.get('current_point_indices', []):
            if idx in owned or not isinstance(idx, int) or not (0 <= idx < len(raw_points)):
                continue
            if idx not in comp_by_index:
                continue
            if not all(math.isfinite(float(v)) for v in raw_points[idx][:3]):
                continue
            owned.add(idx)
            accepted.append(dict(point_index=int(idx), track_id=int(tr['id']),
                                 status=tr['status'],
                                 display_state=tr.get('display_state',
                                     'fresh_supported' if tr['status'] in ('object', 'moving')
                                     else 'fresh_weak'),
                                 xyz=[round(float(v), 3) for v in raw_points[idx][:3]],
                                 compensated_doppler_m_s=round(float(comp_by_index[idx]), 3)))
    return accepted


class TrackingLiveDoppler(original.LiveDoppler):
    def __init__(self, output: Path, shared, assume_stationary=False,
                 tracker_settings=None, alert_settings=None, on_alert_event=None,
                 mover_threshold_m_s=None, compensation_mode="causal",
                 comp_lookahead_frames=2, comp_window_frames=6,
                 cluster_input='hybrid', *, clock=None):
        super().__init__(output)
        self.shared = shared
        self.clock = clock
        if compensation_mode not in ('causal', 'offline-window', 'cached-lag', 'stationary-reference'):
            raise ValueError('compensation_mode must be causal, offline-window, cached-lag, or stationary-reference')
        self.compensation_mode = compensation_mode
        if cluster_input not in ('movers', 'hybrid'):
            raise ValueError('cluster_input must be movers or hybrid')
        self.cluster_input = cluster_input
        self.comp_lookahead_frames = int(comp_lookahead_frames)
        self.comp_window_frames = int(comp_window_frames)
        self._delayed_frames = deque(maxlen=self.comp_window_frames)
        self._offline_compensator = None
        self._imu_full_history = deque(maxlen=450)
        self.mover_threshold_m_s = mover_threshold_m_s
        self.comp_log = self.comp_file = self.comp_status_log = self.comp_status_file = None
        self.tracker = WorldObjectTracker(tracker_settings, assume_stationary=assume_stationary)
        self.alert = AlertDecisionEngine(alert_settings)
        self.alert_lock = threading.Lock()
        self.on_alert_event = on_alert_event  # None for this release: NO actual motor drive.
        self.imu_history = deque(maxlen=100)
        self.imu_lock = threading.Lock()
        self.track_file = self.alert_file = self.events_file = None
        self.track_log = self.alert_log = self.events_log = None
        self.track_frame_count = 0
        self.shared.update(alert_decision=self.alert.latest, alert_zone=self.alert.cfg.dashboard_zone())

    def imu_sample(self, mono_ns, quat, gyro, accel):
        super().imu_sample(mono_ns, quat, gyro, accel)
        with self.imu_lock:
            self._imu_full_history.append((mono_ns / 1e9, tuple(quat),
                                           tuple(gyro), tuple(accel)))
        with self.imu_lock:
            self.imu_history.append((mono_ns / 1e9, tuple(quat)))

    def _orientation_at(self, t):
        with self.imu_lock:
            recent = list(self.imu_history)
        if not recent:
            return None
        times = np.asarray([p[0] for p in recent])
        i = int(np.searchsorted(times, t))
        if 0 < i < len(recent) and times[i] - times[i-1] < 0.15:
            a, b = recent[i-1], recent[i]
            if max(t-a[0], b[0]-t) <= 0.15:
                qa, qb = np.asarray(a[1]), np.asarray(b[1])
                if abs(np.linalg.norm(qa)-1) < 0.1 and abs(np.linalg.norm(qb)-1) < 0.1:
                    try:
                        r = Rotation.from_quat([qa, qb])
                        return Slerp([a[0], b[0]], r)([t]).as_quat()[0]
                    except ValueError:
                        pass
        nearest = min(recent, key=lambda item: abs(item[0]-t))
        if abs(nearest[0]-t) <= 0.12:
            return nearest[1]
        return None

    def _publish(self, decision):
        """Called only while self.alert_lock is held, in either worker or watchdog."""
        self.shared.update(alert_decision=decision)
        if self.alert_log is not None:
            self.alert_log.writerow([decision['host_monotonic_s'], decision['frame_num'],
                                    int(decision['object_detected']), int(decision['alert_active']),
                                    int(decision['alert_triggered']), decision['state'],
                                    decision['reason'], decision['event'] or '',
                                    ';'.join(map(str, decision['moving_track_ids'])),
                                    decision['good_quality_frames'],
                                    decision['capture_to_process_ms']])
        if decision['event'] is not None:
            stamp = datetime.now(timezone.utc).isoformat()
            if self.events_log is not None:
                self.events_log.writerow([stamp, decision['host_monotonic_s'],
                                         decision['frame_num'], decision['event'],
                                         decision['reason'],
                                         ';'.join(map(str, decision['moving_track_ids']))])
                self.events_file.flush()
            print(f"ALERT {decision['event']}: {decision['reason']}", flush=True)
            if self.on_alert_event is not None:
                try:
                    self.on_alert_event(dict(decision))
                except Exception as exc:
                    print(f'ALERT SINK FAILED: {exc!r}', flush=True)

    def process(self, t, fnum, pts):
        """Consume incoming frame; optionally publish a 2-frame-delayed target.

        For offline-window mode, the tracker and dashboard receive the same
        target frame (not the most recently captured frame). No double correction.
        """
        if self.compensation_mode in ('offline-window', 'cached-lag'):
            self._delayed_frames.append((t, fnum, pts))
            if len(self._delayed_frames) < self.comp_window_frames:
                return None
            if self._offline_compensator is None:
                self._offline_compensator = OfflineWindowCompensator(
                    lookahead_frames=self.comp_lookahead_frames,
                    window_frames=self.comp_window_frames,
                    cached=self.compensation_mode == 'cached-lag')
            with self.imu_lock:
                samples = list(self._imu_full_history)
            tick = time.perf_counter()
            compensated = self._offline_compensator.compensate(
                self._delayed_frames, samples)
            if compensated is None:
                return None
            (t, fnum, pts), entry, stats = compensated
            entry['ms'] = round((time.perf_counter()-tick)*1000, 1)
            entry['compensation_mode'] = ('offline_fixed_lag_window' if self.compensation_mode == 'offline-window'
                                          else 'cached_fixed_lag')
            # The base class's _add() drops per-point extra fields. Publish the
            # exact entry here, preserving its source, uncertainty and frame id.
            with self.lock:
                self.seq += 1
                entry['seq'] = self.seq
                self.entries.append(entry)
            v = entry.get('v')
            row = ([f'{t:.6f}', fnum, entry['src'], entry['src'] == 'still',
                    *[f'{x:.4f}' for x in v], len(entry['comp']),
                    f"{entry.get('offline_inlier_fraction', float('nan')):.3f}",
                    f"{entry['ms']:.2f}"] if v is not None else None)
        elif self.compensation_mode == 'stationary-reference':
            # Controlled laboratory baseline ONLY: the antenna MUST be firmly
            # stationary.  With v_sensor=0, corrected Doppler equals raw Doppler.
            # Do not use this on a moving leash: it will mislabel stationary
            # environmental objects as independently moving.
            valid = []
            for p in pts:
                try:
                    x, y, z, d, snr = [float(v) for v in p[:5]]
                except (ValueError, TypeError):
                    continue
                if all(math.isfinite(v) for v in (x,y,z,d,snr)) and x*x+y*y+z*z > 0.01:
                    valid.append([round(x,3), round(y,3), round(d,3), int(abs(d)<0.08)])
            entry = dict(t=round(t,4), frame_num=fnum, src='still',
                         v=[0.,0.,0.], comp=valid,
                         raw=[round(float(p[3]),3) for p in pts],
                         ms=0., compensation_mode='stationary_reference')
            with self.lock:
                self.seq += 1
                entry['seq'] = self.seq
                self.entries.append(entry)
            row = [f'{t:.6f}', fnum, 'still', True, '0','0','0',len(valid),'nan','0']
        else:
            # Legacy real-time causal model, unchanged for A/B comparison.
            row = super().process(t, fnum, pts)
        return self._track_compensated_frame(t, fnum, pts, row)

    def _track_compensated_frame(self, t, fnum, pts, row):
        with self.lock:
            latest = self.entries[-1] if self.entries else None
        if latest is None:
            return row
        src, v = latest['src'], latest['v']
        # The offline algorithm aligns radar frame timestamps to IMU time
        # using the calibrated TIME_OFFSET_S (zero unless calibrated).
        pose_time = t + (float(self.C.TIME_OFFSET_S)
                         if self.C is not None and self.compensation_mode != 'causal'
                         else 0.0)
        quat = self._orientation_at(pose_time)
        if self.compensation_mode == 'stationary-reference' and quat is None:
            # The stationary reference does not require an IMU pose; use an
            # identity constant orientation only when this explicit mode is on.
            quat = [0.,0.,0.,1.]
        threshold = (self.mover_threshold_m_s if self.mover_threshold_m_s is not None
                     else float(getattr(self.C, 'MOVER_MIN_SPEED', 0.5)))
        # Never treat an unmatched entry, absent orientation, or stale/held ego
        # estimate as trustworthy post-compensation mover evidence.
        same_frame = latest.get('frame_num', fnum) == fnum
        entry = latest if same_frame else None
        # The original offline curve has an 'interp' source for frames filled
        # by neighboring RANSAC anchors. It is legitimate evidence when its
        # covariance is reasonable, unlike causal 'held' (blind reuse).
        allowed = ('radar', 'still', 'interp') if self.compensation_mode in ('offline-window','cached-lag') \
                  else ('radar', 'still')
        sigma = float(latest.get('sigma_max_m_s', 0.))
        if self.compensation_mode in ('offline-window','cached-lag') and (not math.isfinite(sigma) or sigma > 0.50):
            allowed = ()
        movers = extract_movers(pts, entry, threshold_m_s=threshold,
                                trusted_sources=allowed if
                                quat is not None and self.C is not None and v is not None
                                else ())
        trusted = bool(movers.trusted and quat is not None and self.C is not None)
        # In hybrid mode, DBSCAN receives ALL valid compensated XYZ points.
        # The is_mover subset is preserved as motion-seed indices; no new
        # track may be born without spatially coherent, repeated motion seeds.
        if self.cluster_input == 'hybrid' and trusted:
            spatial = [(r['x_m'], r['y_m'], r['z_m'], r['doppler_comp_m_s'],
                        float(pts[r['point_index']][4])) for r in movers.records]
            point_ids = [r['point_index'] for r in movers.records]
        elif self.cluster_input == 'hybrid':
            spatial, point_ids = [], []
        else:
            spatial, point_ids = movers.points, movers.indices
        tracks = self.tracker.update(
            t, fnum, spatial, quat=quat, ego_velocity=v,
            ego_source=src if trusted and v is not None else 'none',
            point_indices=point_ids, doppler_already_compensated=True,
            motion_seed_indices=movers.indices if self.cluster_input == 'hybrid' else None,
            motion_gate_birth=self.cluster_input == 'hybrid')
        tracks['compensated_points'] = movers.compensated_count
        tracks['mover_points'] = movers.moving_count
        tracks['raw_points'] = len(pts)
        tracks['compensation_mode'] = ('offline_fixed_lag_window' if self.compensation_mode == 'offline-window' else 'cached_fixed_lag' if self.compensation_mode == 'cached-lag'
                                       else 'stationary_reference_zero_ego' if self.compensation_mode == 'stationary-reference'
                                       else 'causal_live_doppler_then_is_mover')
        tracks['offline_sigma_max_m_s'] = latest.get('sigma_max_m_s')
        tracks['imu_tail_hold_ms'] = latest.get('imu_tail_hold_ms')
        tracks['imu_trimmed_frames'] = latest.get('imu_trimmed_frames', 0)
        tracks['effective_future_frames'] = latest.get('effective_future_frames')
        tracks['compensation_window_ms'] = latest.get('ms')
        tracks['mover_threshold_m_s'] = threshold
        tracks['clustering_input'] = ('all_trusted_compensated_points_cluster_motion_gated'
                                      if self.cluster_input == 'hybrid' else
                                      'compensated_is_mover_points_only')
        tracks['cluster_input_mode'] = self.cluster_input
        tracks['spatial_input_points'] = len(spatial)
        tracks['compensation_trusted'] = trusted
        tracks['compensation_reason'] = movers.reason
        if latest.get('offline_status'):
            tracks['compensation_reason'] += ': ' + str(latest['offline_status'])
        tracks['ego_velocity_m_s'] = [round(float(a), 3) for a in v] if v is not None else None
        tracks['ego_speed_m_s'] = (round(float(np.linalg.norm(v)), 3)
                                   if v is not None else None)
        if self.comp_log is not None:
            for r in movers.records:
                self.comp_log.writerow([
                    f'{t:.6f}', fnum, r['point_index'], r['x_m'], r['y_m'],
                    r['z_m'], r['doppler_raw_m_s'], r['doppler_comp_m_s'],
                    int(r['is_mover']), r['ego_source']])
        if self.comp_status_log is not None:
            self.comp_status_log.writerow([f'{t:.6f}', fnum, len(pts),
                movers.compensated_count, movers.moving_count,
                int(trusted), movers.reason, threshold])
        tracks['doppler_status'] = src
        tracks['imu_pose_available'] = quat is not None
        # A matched point is always from THIS tracker frame, not from the
        # asynchronously-updated raw radar /api/latest 'points' value.
        tracks['frame_points'] = [[round(float(v), 3) for v in p[:5]] for p in pts]
        tracks['compensation_debug_points'] = movers.records
        tracks['object_points'] = select_final_object_points(
            pts, movers.records, tracks['tracks'],
            include_nonmoving=self.cluster_input == 'hybrid')
        # Candidate points are genuine current-frame returns, but not verified
        # objects. Keep them SEPARATE from confirmed object_points / alert logic.
        tracks['tentative_points'] = select_final_object_points(
            pts, movers.records,
            [tr for tr in tracks['tracks'] if not tr.get('confirmed') and
             tr.get('display_state') == 'tentative_fresh'],
            include_nonmoving=self.cluster_input == 'hybrid',
            include_tentative=True)
        tracks['displayed_object_count'] = len({p['track_id'] for p in tracks['object_points']})
        self.shared.update(object_tracking=tracks)
        now = time.monotonic() if self.clock is None else self.clock()
        lag = max(0.0, now - t)
        with self.alert_lock:
            d = self.alert.update(t, fnum, tracks,
                                  imu_pose_available=quat is not None,
                                  capture_to_process_s=lag)
            self._publish(d)
        if self.track_log is not None:
            for tr in tracks['tracks']:
                self.track_log.writerow([
                    f'{t:.6f}', fnum, tr['id'], tr['status'], tr['confirmed'],
                    tr['lateral_m'], tr['forward_m'], tr['distance_m'],
                    tr['x_m'], tr['y_m'], tr['z_m'], tr['speed_m_s'],
                    tr['radial_m_s'], tr['points'], tr['current_points'],
                    tr['supporting_frames'], tr['hits'], src, int(quat is not None),
                    ';'.join(map(str, tr.get('current_point_indices', [])))])
            self.track_frame_count += 1
            if self.track_frame_count % 40 == 0:
                if self.comp_file:
                    self.comp_file.flush()
                if self.comp_status_file:
                    self.comp_status_file.flush()
                self.track_file.flush()
                if self.alert_file:
                    self.alert_file.flush()
        return row

    def watchdog(self, now=None):
        """Call in BOTH dashboard and headless main loops to clear stale alerts."""
        with self.alert_lock:
            decision = self.alert.expire(time.monotonic() if now is None else now)
            if decision is not None:
                self._publish(decision)

    def _run_without_recording(self, stop):
        """Run the SAME causal LiveDoppler.process() with no filesystem writes.

        The teammate-owned live_doppler.py writes live_ego.csv unconditionally.
        Instead of modifying their algorithm or creating a temporary directory,
        initialize its existing compensation dependencies here and invoke the
        inherited process() directly for each queued frame.
        """
        try:
            path = str(original.HERE / 'test_compensate')
            if path not in sys.path:
                sys.path.insert(0, path)
            import compensate as C
            self.np, self.Rot, self.C = np, Rotation, C
            self.R_ir = Rotation.from_matrix(C.R_IMU_FROM_RADAR)
            self.static_thr = max(C.STATIC_MIN,
                                  C.STATIC_K * math.hypot(C.SIGMA_D, C.MODEL_SIGMA))
            self.status = 'running'
        except Exception as exc:
            self.status = f'compensation off ({type(exc).__name__}: {exc})'
            print('LIVE DOPPLER:', self.status, flush=True)
        while not stop.is_set():
            try:
                t, fnum, pts = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.process(t, fnum, pts)
            except Exception as exc:
                self.status = f'FAILED: {type(exc).__name__}: {exc}'
                print('LIVE TRACKING FAILED:', repr(exc), flush=True)
                break
            finally:
                self.q.task_done()

    def run(self, stop):
        if self.output is None:
            try:
                self._run_without_recording(stop)
            finally:
                with self.alert_lock:
                    if self.alert.last_t is not None:
                        decision = self.alert.expire(
                            self.alert.last_t + self.alert.cfg.stale_timeout_s + 0.001)
                        if decision is not None:
                            self._publish(decision)
            return
        try:
            with (self.output / 'object_tracks.csv').open('w', newline='', encoding='utf-8') as tf, \
                 (self.output / 'alert_decisions.csv').open('w', newline='', encoding='utf-8') as af, \
                 (self.output / 'alert_events.csv').open('w', newline='', encoding='utf-8') as ef, \
                 (self.output / 'points_compensated_live.csv').open('w', newline='', encoding='utf-8') as cf, \
                 (self.output / 'compensation_frames.csv').open('w', newline='', encoding='utf-8') as sf:
                self.track_file, self.alert_file, self.events_file = tf, af, ef
                self.comp_file, self.comp_status_file = cf, sf
                self.comp_log, self.comp_status_log = csv.writer(cf), csv.writer(sf)
                self.comp_log.writerow(['host_monotonic_s', 'frame_num', 'point_index',
                    'x_m', 'y_m', 'z_m', 'doppler_raw_m_s', 'doppler_comp_m_s',
                    'is_mover', 'ego_source'])
                self.comp_status_log.writerow(['host_monotonic_s', 'frame_num',
                    'raw_points', 'compensated_points', 'mover_points',
                    'ego_trusted', 'reason', 'mover_threshold_m_s'])
                self.track_log, self.alert_log, self.events_log = csv.writer(tf), csv.writer(af), csv.writer(ef)
                self.track_log.writerow([
                    'host_monotonic_s','frame_num','object_id','status','confirmed',
                    'lateral_m','forward_m','distance_m','world_x_m','world_y_m',
                    'world_z_m','speed_m_s','radial_m_s','pooled_points','current_points',
                    'supporting_frames','track_hits','ego_source','imu_pose_available',
                    'current_point_indices'])
                self.alert_log.writerow([
                    'host_monotonic_s','frame_num','object_detected','alert_active',
                    'alert_triggered','state','reason','event','moving_track_ids',
                    'good_quality_frames','capture_to_process_ms'])
                self.events_log.writerow([
                    'host_time_utc','host_monotonic_s','frame_num','event','reason','moving_track_ids'])
                super().run(stop)
                # Force output low on shutdown. Publish while files still open.
                with self.alert_lock:
                    if self.alert.last_t is not None:
                        d = self.alert.expire(self.alert.last_t + self.alert.cfg.stale_timeout_s + 0.001)
                        if d:
                            self._publish(d)
                    # Prevent the watchdog from writing to files while they close.
                    self.alert_log = self.events_log = None
                    self.alert_file = self.events_file = None
                    self.comp_file = self.comp_status_file = None
                    self.comp_log = self.comp_status_log = None
        finally:
            with self.alert_lock:
                self.track_log = self.alert_log = self.events_log = None
                self.track_file = self.alert_file = self.events_file = None
                self.comp_file = self.comp_status_file = None
                self.comp_log = self.comp_status_log = None
