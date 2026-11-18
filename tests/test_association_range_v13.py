"""A/B regression: min detection distance + confirmed-track recovery.

Synthetic point clouds, not evidence of physical dog-detection accuracy.
"""
import unittest
import numpy as np
from object_tracker import TrackerSettings, WorldObjectTracker
from alert_logic import AlertSettings, AlertDecisionEngine
from tracking_live_doppler import select_final_object_points


def cloud(y=4.5, x=0., n=12):
    # Compact contiguous radar target in sensor XYZ (with signed compensated Doppler).
    return [(x + .035*(i%4-1.5), y + .033*(i//4-1), .02*((i%3)-1), -.8, 14.)
            for i in range(n)]


class AssocRangeTests(unittest.TestCase):
    def tracker(self, enable=True, min_range=.45):
        s = TrackerSettings.compensated_movers()
        s.reacquire_confirmed_tracks = enable
        s.min_range_m = min_range
        return WorldObjectTracker(s, assume_stationary=True)

    def update(self, tr, t, frame, points):
        return tr.update(t, frame, points, quat=[0,0,0,1],
                         ego_velocity=[0,0,0], ego_source='still',
                         doppler_already_compensated=True,
                         point_indices=np.arange(len(points)))

    def confirm(self, tr, y=4.5):
        output = None
        for frame in range(1, 9):
            output = self.update(tr, .055*(frame-1), frame, cloud(y=y))
        ids = [v['id'] for v in output['tracks'] if v['confirmed']]
        self.assertTrue(ids)
        return ids[0]

    def test_compact_current_frame_reconnects_confirmed_track_after_pooled_gap(self):
        tr = self.tracker()
        tid = self.confirm(tr)
        # History only covers .22 s; observation is delayed .23 s from last.
        res = self.update(tr, 7*.055+.23, 100, cloud())
        live = [v for v in res['tracks'] if v['id']==tid]
        self.assertEqual(len(live), 1)
        self.assertEqual(live[0]['association_kind'], 'reacquired')
        self.assertGreater(len(live[0]['current_point_indices']), 0)
        self.assertNotEqual(live[0]['status'], 'moving',
                            'recovered geometry is not new verified motion')
        self.assertEqual(res['assignment_diagnostics']['recovery_matches'], 1)
        raw = cloud()
        records=[dict(point_index=i, doppler_comp_m_s=-.8, is_mover=True)
                 for i in range(len(raw))]
        final=select_final_object_points(raw,records,res['tracks'],include_nonmoving=True)
        self.assertEqual(len(final), len(raw))

    def test_baseline_without_fallback_coasts_after_same_gap(self):
        tr = self.tracker(enable=False)
        tid = self.confirm(tr)
        res = self.update(tr, 7*.055+.23, 100, cloud())
        state = next(v for v in res['tracks'] if v['id']==tid)
        self.assertEqual(state['status'], 'coasting')
        self.assertEqual(state['current_point_indices'], [])
        self.assertEqual(res['assignment_diagnostics']['recovery_matches'], 0)

    def test_distant_clutter_cannot_use_recovery_gate(self):
        tr = self.tracker()
        tid = self.confirm(tr)
        res = self.update(tr, 7*.055+.23, 100, cloud(y=6.5))
        state = next(v for v in res['tracks'] if v['id']==tid)
        self.assertEqual(state['current_point_indices'], [])
        self.assertEqual(res['assignment_diagnostics']['recovery_matches'], 0)

    def test_near_zone_excludes_new_tracking_but_raw_points_remain(self):
        tr=self.tracker(min_range=3.5)
        for i in range(8):
            res=self.update(tr, i*.055,i+1,cloud(y=3.1))
        self.assertEqual(res['visible_track_count'],0)
        self.assertEqual(res['raw_cluster_count'],0)
        self.assertAlmostEqual(res['min_object_range_m'],3.5)
        tr2=self.tracker(min_range=3.5)
        self.assertTrue(self.confirm(tr2,y=4.6))

    def test_alert_near_range_gate_uses_euclidean_distance(self):
        alert=AlertDecisionEngine(AlertSettings(min_range_m=3.5))
        near=dict(distance_m=3.4,lateral_m=0.,forward_m=3.4)
        distant=dict(distance_m=4.0,lateral_m=0.,forward_m=4.)
        self.assertFalse(alert._in_zone(near))
        self.assertTrue(alert._in_zone(distant))

    def test_fallback_never_born_from_single_frame_noise(self):
        tr = self.tracker()
        res = self.update(tr,0.,1,cloud())
        self.assertEqual(res['visible_track_count'],0)
        self.assertEqual(res['assignment_diagnostics']['recovery_matches'],0)


if __name__ == '__main__': unittest.main()
