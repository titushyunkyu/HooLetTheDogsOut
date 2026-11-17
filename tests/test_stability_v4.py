"""Regression tests for v4 object-identity and alert-stability changes."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from object_tracker import WorldObjectTracker
from alert_logic import AlertDecisionEngine


def person(y, d=-0.9):
    return [(0.02 * (i%3 - 1), y + .03 * (i//3-1), .02*(i%2), d, 12.)
            for i in range(9)]


class StabilityTests(unittest.TestCase):
    def test_one_moving_target_keeps_id_through_short_unreliable_ego_gap(self):
        tracker = WorldObjectTracker()
        ids = set()
        saw_coast = False
        for f in range(32):
            t = .055*f
            quality = 'none' if 12 <= f <= 14 else 'still'
            res = tracker.update(t, f, person(4.0 - .9*t),
                                 quat=[0,0,0,1], ego_velocity=[0,0,0], ego_source=quality)
            if f in (12, 13, 14):
                self.assertEqual(res['moving_count'], 0)
                saw_coast |= any(a['status'] in ('coasting', 'motion_unverified') for a in res['tracks'])
            if f >= 7:
                ids.update(a['id'] for a in res['tracks'] if a['confirmed'])
        self.assertTrue(saw_coast)
        self.assertEqual(ids, {1}, ids)
        self.assertEqual(res['track_reset_count'], 0)

    def test_stable_static_scene_with_sparse_random_noise_never_moves(self):
        tracker, alerts = WorldObjectTracker(), AlertDecisionEngine()
        rng = np.random.default_rng(111)
        triggers = 0
        for f in range(50):
            noise = [(float(x),float(y),float(z),float(d),12.)
                     for x,y,z,d in zip(rng.uniform(-3,3,18),
                                        rng.uniform(1,7,18),
                                        rng.uniform(-1,1,18),
                                        rng.uniform(-1,1,18))]
            obs = tracker.update(.055*f, f, person(3.0, 0.0) + noise,
                                 quat=[0,0,0,1], ego_velocity=[0,0,0], ego_source='still')
            alert = alerts.update(.055*f, f, obs, imu_pose_available=True)
            triggers += int(alert['alert_triggered'])
            self.assertLessEqual(obs['visible_track_count'], tracker.cfg.max_active_tracks)
        self.assertEqual(triggers, 0)

    def test_alert_hold_and_rearm_without_flicker(self):
        eng = AlertDecisionEngine()
        tr = dict(id=9, status='moving', confirmed=True, distance_m=3,
                  lateral_m=0.,forward_m=3., points=12, current_points=7, recent_strong_observations=4,
                  supporting_frames=4,hits=10,age_s=.4,measurement_age_s=0)
        events = []
        for f in range(40):
            # Strong moving evidence except for a brief dropout after activation.
            tracks = [] if 8 <= f <= 13 else [tr]
            result = eng.update(.055*f,f,dict(quality='radar',tracks=tracks),
                                imu_pose_available=True)
            if result['event']:
                events.append((f,result['event']))
        self.assertEqual(events, [(3,'ON')], events)
        self.assertTrue(result['alert_active'])
        # Prolonged dropout must clear a held level, without a new pulse.
        for f in range(40, 65):
            result=eng.update(.055*f,f,dict(quality='none',tracks=[]),imu_pose_available=True)
            if result['event']:
                events.append((f,result['event']))
        self.assertEqual([ev for _,ev in events], ['ON','OFF'])
        self.assertFalse(result['alert_active'])

    def test_random_clusters_dont_become_30_alerting_objects(self):
        rng = np.random.default_rng(9)
        tracker, alert_engine = WorldObjectTracker(), AlertDecisionEngine()
        on_count = 0
        for f in range(35):
            # 35 uncorrelated returns uniformly distributed in a large room.
            points = [(float(x),float(y),float(z),float(d),9.) for x,y,z,d in
                      zip(rng.uniform(-4,4,35),rng.uniform(1,8,35),
                          rng.uniform(-1.5,1.5,35),rng.uniform(-2,2,35))]
            res = tracker.update(f*.055, f, points, quat=[0,0,0,1],
                                 ego_velocity=[0,0,0], ego_source='still')
            decision = alert_engine.update(f*.055,f,res,imu_pose_available=True)
            on_count+=int(decision['alert_triggered'])
        self.assertEqual(on_count,0)

if __name__ == '__main__':
    unittest.main()
