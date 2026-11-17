"""Regression checks specific to the new post-compensation input architecture."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from postcomp_filter import extract_movers
from object_tracker import WorldObjectTracker, TrackerSettings
from alert_logic import AlertSettings, AlertDecisionEngine


class PostCompV7Tests(unittest.TestCase):
    def test_compensated_filter_not_raw_doppler(self):
        raw = [(0,0,0,0,5), (0,2,0,-1,10), (0,3,0,0,10)]
        comp = {'src':'still', 'comp':[[0,2,-.1,1],[0,3,-.8,0]]}
        got=extract_movers(raw, comp)
        self.assertEqual(got.indices,[2])
        self.assertEqual(got.moving_count,1)
        self.assertAlmostEqual(got.points[0][3],-.8)
        self.assertEqual(got.records[0]['point_index'],1)
        self.assertFalse(got.records[0]['is_mover'])

    def test_stale_or_held_fails_closed(self):
        raw = [(0,2,0,-1,10)]
        for src in ('held','none','off'):
            got=extract_movers(raw, {'src':src,'comp':[[0,2,-1,0]]})
            self.assertEqual(got.points,[])
            self.assertFalse(got.records[0]['is_mover'])

    def test_shape_mismatch_does_not_corrupt_indices(self):
        p=[(0,2,0,-1,10),(0,3,0,-1,10)]
        got=extract_movers(p, {'src':'still','comp':[[0,2,-.8,0]]})
        self.assertFalse(got.trusted)
        self.assertEqual(got.moving_count,0)
        self.assertIn('mismatch', got.reason)

    def test_no_double_ego_compensation_and_index_tracking(self):
        tr=WorldObjectTracker(TrackerSettings.compensated_movers())
        for f in range(9):
            t=f*.055
            cloud=[(0.02*(i%3),4-.9*t,.1,-.9,12) for i in range(8)]
            o=tr.update(t,f,cloud,quat=[0,0,0,1],ego_velocity=[0,-.4,0],
                        ego_source='radar',point_indices=list(range(10,18)),
                        doppler_already_compensated=True)
        moving=[x for x in o['tracks'] if x['status']=='moving']
        self.assertTrue(moving)
        self.assertAlmostEqual(moving[0]['radial_m_s'],-.9)
        self.assertEqual(moving[0]['current_point_indices'],list(range(10,18)))

    def test_stationary_background_not_a_cluster_or_alert(self):
        tr=WorldObjectTracker(TrackerSettings.compensated_movers())
        alerts=AlertDecisionEngine(AlertSettings(min_pooled_points=4,min_current_points=3,
                                                 min_supporting_frames=2,
                                                 min_recent_strong_observations=3))
        ever=False
        for f in range(18):
            t=f*.055
            pts=[(0.1,2,0,-.75,10)]*14
            comp={'src':'still','comp':[[0.1,2,0,1] for _ in pts]}
            mov=extract_movers(pts,comp)
            result=tr.update(t,f,mov.points,quat=[0,0,0,1],
                             ego_velocity=[0,0,0],ego_source='still',
                             point_indices=mov.indices,doppler_already_compensated=True)
            decision=alerts.update(t,f,result,imu_pose_available=True)
            ever |= decision['alert_triggered']
            self.assertEqual(result['raw_cluster_count'],0)
        self.assertFalse(ever)

    def test_approaching_target_can_alert_after_postfilter(self):
        tr=WorldObjectTracker(TrackerSettings.compensated_movers())
        alerts=AlertDecisionEngine(AlertSettings(min_pooled_points=4,min_current_points=3,
                                                 min_supporting_frames=2,
                                                 min_recent_strong_observations=3))
        triggered=False
        for f in range(20):
            t=f*.055
            raw=[(0,2,0,0,10)]*15 + [(.02*(i%3),4-t*.9,.1,-.9,12) for i in range(8)]
            comp={'src':'still','comp':[[0,2,0.01,1]]*15+[[0,4-t*.9,-.9,0]]*8}
            moving=extract_movers(raw,comp)
            self.assertEqual(moving.indices,list(range(15,23)))
            out=tr.update(t,f,moving.points,quat=[0,0,0,1],
                          ego_velocity=[0,0,0],ego_source='still',
                          point_indices=moving.indices,doppler_already_compensated=True)
            d=alerts.update(t,f,out,imu_pose_available=True)
            triggered |= d['alert_triggered']
        self.assertTrue(triggered)

if __name__=='__main__': unittest.main()
