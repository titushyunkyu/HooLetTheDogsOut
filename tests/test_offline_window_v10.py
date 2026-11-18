"""Offline-source parity and frame alignment regressions for the fixed-lag mode."""
import sys
import math
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline_window_compensation import (OfflineWindowCompensator,
                                         build_imu_data)
from tracking_live_doppler import TrackingLiveDoppler
from radar_live_dashboard import SharedState


def synthetic():
    start = time.monotonic() - 2
    imu = [(start + s * .04, [0., 0., 0., 1.], [0., 0., 0.],
            [0., 0., 9.81]) for s in range(52)]
    radar = []
    for k in range(14):
        t = start + .35 + k * .055
        background = [(-1. + .2*(j%5), 2.5 + .1*(j//5), 0., 0., 8.)
                      for j in range(20)]
        person = [(.02*(j%4), 3.5 - .85*k*.055, .08, -.85, 9.)
                  for j in range(8)]
        radar.append((t, k + 100, background + person))
    return imu, radar


class FixedLagTests(unittest.TestCase):
    def test_offline_stillness_and_accelerometer(self):
        comp = OfflineWindowCompensator()
        imu, _ = synthetic()
        d = build_imu_data(imu, comp.C)
        self.assertIsNotNone(d)
        self.assertTrue(d['still'][-1])
        self.assertEqual(d['lin'], None)

    def test_uses_offline_two_pass_and_preserves_target_points(self):
        imu, radar = synthetic()
        engine = OfflineWindowCompensator(lookahead_frames=2, window_frames=6)
        target, entry, stats = engine.compensate(radar[:6], imu)
        self.assertEqual(target[1], 103)  # 4th of 6; 2 future frames
        self.assertEqual(entry['frame_num'], 103)
        self.assertEqual(len(entry['comp']), 28)
        self.assertEqual(entry['src'], 'still')
        self.assertTrue(all(abs(v[2]) < .05 for v in entry['comp'][:20]))
        self.assertTrue(all(abs(v[2] + .85) < .05 for v in entry['comp'][20:]))
        self.assertEqual(len(entry['v']), 3)
        self.assertAlmostEqual(np.linalg.norm(entry['v']), 0., places=5)
        self.assertTrue(engine.C.FUSE_ACCEL)
        self.assertIn('sigma_max_m_s', stats)

    def test_short_imu_tail_hold_and_stale_rejection(self):
        imu, radar = synthetic()
        engine = OfflineWindowCompensator()
        tail = radar[5][0]
        truncated = [s for s in imu if s[0] <= tail - .015]
        _, entry, stats = engine.compensate(radar[:6], truncated)
        self.assertNotEqual(entry['src'], 'none')
        self.assertGreater(stats['imu_tail_hold_ms'], 0)
        # A future context frame may lack a recent IMU sample; v12 now
        # drops that future frame instead of losing the delayed target.
        older = [s for s in imu if s[0] <= tail - .13]
        _, entry, stats = engine.compensate(radar[:6], older)
        self.assertEqual(entry['src'], 'still')
        self.assertGreaterEqual(stats['imu_trimmed_frames'], 1)
        self.assertEqual(entry['frame_num'], radar[3][1])
        # But an IMU stream too stale even for the target must fail closed.
        very_old = [s for s in imu if s[0] <= tail - .24]
        _, entry, stats = engine.compensate(radar[:6], very_old)
        self.assertEqual(entry['src'], 'none')
        self.assertEqual(entry['comp'], [])

    def test_no_imu_fails_closed(self):
        _, radar = synthetic()
        result = OfflineWindowCompensator().compensate(radar[:6], [])
        self.assertEqual(result[1]['src'], 'none')
        self.assertEqual(result[1]['comp'], [])

    def test_tracking_dashboard_pairs_target_points_not_future_frame(self):
        imu, radar = synthetic()
        comp = OfflineWindowCompensator()
        with tempfile.TemporaryDirectory() as path:
            shared = SharedState()
            live = TrackingLiveDoppler(
                None, shared, compensation_mode='offline-window',
                comp_window_frames=6, comp_lookahead_frames=2)
            live.C = comp.C
            live.np = np
            live.Rot = Rotation
            live.R_ir = comp.R_ir
            live.status = 'running'
            live.static_thr = .125
            for t, q, g, a in imu:
                live.imu_sample(int(t*1e9), q, g, a)
            for frame in radar[:9]:
                live.process(*frame)
            out = shared.snapshot()['object_tracking']
            self.assertEqual(out['frame_num'], radar[6][1])
            self.assertEqual(out['frame_points'][20][1], round(radar[6][2][20][1],3))
            self.assertEqual(out['mover_points'], 8)
            self.assertEqual(out['compensation_mode'], 'offline_fixed_lag_window')
            self.assertEqual(len(out['compensation_debug_points']), 28)
            self.assertTrue(all(i['point_index'] >= 20 for i in out['compensation_debug_points']
                                if i['is_mover']))
            self.assertEqual(list(Path(path).iterdir()), [])

    def test_full_mode_calls_original_offline_pipeline_not_a_copy(self):
        imu, radar = synthetic()
        engine = OfflineWindowCompensator(cached=False)
        with patch.object(engine.C, 'run_pipeline', wraps=engine.C.run_pipeline) as used:
            _, entry, _ = engine.compensate(radar[:6], imu)
            used.assert_called_once()
        self.assertEqual(entry['src'], 'still')

    def test_cached_mode_does_not_recompute_full_window(self):
        imu, radar = synthetic()
        engine = OfflineWindowCompensator(cached=True)
        with patch.object(engine.C, 'run_pipeline', side_effect=AssertionError('costly full rerun')):
            for k in range(5,8):
                _, entry, _ = engine.compensate(radar[k-5:k+1], imu)
                self.assertEqual(entry['src'], 'still')
        self.assertTrue(engine._fit_cache)

    def test_cached_mode_runs_same_time_aligned_pipeline(self):
        imu, radar = synthetic()
        exact = OfflineWindowCompensator(cached=False)
        cached = OfflineWindowCompensator(cached=True)
        for k in range(5, 12):
            target_a, entry_a, _ = exact.compensate(radar[k-5:k+1], imu)
            target_b, entry_b, _ = cached.compensate(radar[k-5:k+1], imu)
            self.assertEqual(target_a[1], target_b[1])
            self.assertEqual(len(entry_a['comp']), len(entry_b['comp']))
            self.assertEqual(entry_a['src'], 'still')
            self.assertEqual(entry_b['src'], 'still')
            self.assertEqual(entry_a['comp'], entry_b['comp'])

    def test_cached_live_mode_keeps_source_and_frame_indices(self):
        imu, radar = synthetic()
        comp = OfflineWindowCompensator(cached=True)
        shared = SharedState()
        live = TrackingLiveDoppler(None, shared, compensation_mode='cached-lag')
        live.C, live.np, live.Rot, live.R_ir = comp.C, np, Rotation, comp.R_ir
        live.status = 'running'
        for t, q, g, a in imu:
            live.imu_sample(int(t*1e9), q, g, a)
        for frame in radar[:10]:
            live.process(*frame)
        o = shared.snapshot()['object_tracking']
        self.assertEqual(o['frame_num'], radar[7][1])
        self.assertEqual(o['compensation_mode'], 'cached_fixed_lag')
        self.assertEqual(o['mover_points'], 8)
        self.assertGreaterEqual(o['compensation_window_ms'], 0)

    def test_late_results_cannot_trigger_alert(self):
        imu, radar = synthetic()
        comp = OfflineWindowCompensator()
        live = TrackingLiveDoppler(None, SharedState(), compensation_mode='offline-window')
        live.C, live.np, live.Rot, live.R_ir = comp.C, np, Rotation, comp.R_ir
        live.status = 'running'
        for t, q, g, a in imu:
            live.imu_sample(int(t*1e9), q, g, a)
        for frame in radar:
            live.process(*frame)
        decision = live.shared.snapshot()['alert_decision']
        self.assertFalse(decision['alert_triggered'])
        self.assertFalse(decision['alert_active'])
        self.assertGreater(decision['capture_to_process_ms'], 250.)


if __name__ == '__main__':
    unittest.main()
