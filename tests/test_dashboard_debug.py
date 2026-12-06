"""Live overlay must only label points from the same received frame."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from object_tracker import WorldObjectTracker
from alert_logic import AlertDecisionEngine
from tracking_panel import build_live_dashboard


def sample_points(y=3.0):
    noise = [(4.5, 6, 1, 0, 2)]
    return noise + [(0.02*(j % 3 - 1), y+0.02*(j//3-1), 0.02*(j%2), 0.0, 12.0)
                    for j in range(7)]

class DebugOverlayTests(unittest.TestCase):
    def test_raw_clusters_link_to_original_point_indices(self):
        tracker = WorldObjectTracker()
        for f in range(7):
            points = sample_points()
            r = tracker.update(f*0.055, f, points,
                               quat=[0,0,0,1], ego_velocity=[0,0,0], ego_source='still')
        self.assertEqual(r['raw_cluster_count'], 1)
        self.assertEqual(set(r['raw_clusters'][0]['point_indices']), set(range(1,8)))
        self.assertEqual(r['object_count'], 1)
        self.assertEqual(set(r['tracks'][0]['current_point_indices']), set(range(1,8)))
        self.assertTrue(all(i < len(points) for i in r['tracks'][0]['current_point_indices']))

    def test_short_ego_outage_preserves_identity_and_raw_clusters(self):
        tracker = WorldObjectTracker()
        for f in range(7):
            tracker.update(f*0.055, f, sample_points(),
                           quat=[0,0,0,1], ego_velocity=[0,0,0], ego_source='still')
        r = tracker.update(7*0.055, 7, sample_points(),
                           quat=[0,0,0,1], ego_velocity=[0,0,0], ego_source='none')
        self.assertEqual(r['track_reset_count'], 0)
        self.assertEqual(r['ego_quality_gaps'], 1)
        self.assertGreater(r['raw_cluster_count'], 0)
        self.assertGreaterEqual(r['visible_track_count'], 1)
        self.assertEqual(r['moving_count'], 0)

    def test_last_alert_object_id_and_position_retained(self):
        engine = AlertDecisionEngine()
        tr = dict(id=21, status='moving', confirmed=True,
                  distance_m=3.01, lateral_m=0.2, forward_m=3.0, points=12,
                  current_points=7, recent_strong_observations=4, supporting_frames=4, hits=6,
                  age_s=.3, measurement_age_s=0.)
        for f in range(5):
            decision = engine.update(f*0.055, f, dict(quality='radar',tracks=[tr]),
                                     imu_pose_available=True)
        self.assertTrue(decision['alert_active'])
        self.assertEqual(decision['alert_target_ids'], [21])
        self.assertEqual(decision['last_alert_objects'][0]['id'], 21)
        decision = engine.update(5*0.055, 5, dict(quality='none',tracks=[]),
                                 imu_pose_available=True)
        self.assertTrue(decision['alert_active'])  # short loss is held, not a new pulse
        self.assertFalse(decision['alert_triggered'])
        for f in range(6, 18):
            decision = engine.update(f*0.055, f, dict(quality='none',tracks=[]),
                                     imu_pose_available=True)
        self.assertFalse(decision['alert_active'])
        self.assertEqual(decision['alert_target_ids'], [])
        self.assertEqual(decision['last_alert_track_ids'], [21])

    def test_clean_before_after_dashboard(self):
        html = build_live_dashboard()
        self.assertIn('id="before"', html)
        self.assertIn('id="after"', html)
        self.assertIn('object_points', html)
        self.assertIn('drawAlertZone', html)
        self.assertIn('const XM=10,YM=10', html)
        self.assertNotIn('id="yz"', html)
        self.assertNotIn('id="algXY"', html)


if __name__ == '__main__':
    unittest.main()
