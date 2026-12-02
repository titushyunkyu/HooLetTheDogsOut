"""v14 tests: actual same-frame Kalman-guided recovery, display vs alert safety.
These are synthetic software regression tests, NOT physical detection validation.
"""
import unittest
import numpy as np
from object_tracker import TrackerSettings, WorldObjectTracker
from tracking_live_doppler import select_final_object_points
from alert_logic import AlertSettings, AlertDecisionEngine


def cloud(y=4.6, x=0.0, n=12, dop=-0.8):
    return [(x + .025*(i%3-1), y+.025*(i//3-2), .01*(i%3-1), dop, 12.)
            for i in range(n)]


class KalmanGuidedV14Tests(unittest.TestCase):
    def setup_tracker(self, guided=True, min_range=3.5):
        s=TrackerSettings.compensated_movers()
        s.min_range_m=min_range
        s.kalman_guided_recovery=guided
        return WorldObjectTracker(s, assume_stationary=True)

    def step(self, tracker, frame, points, t=None, source='still'):
        if t is None:
            t=(frame-1)*.055
        return tracker.update(t, frame, points,
            quat=[0,0,0,1],ego_velocity=[0,0,0],ego_source=source,
            point_indices=list(range(len(points))),
            doppler_already_compensated=True)

    def confirmed(self, tr):
        for f in range(1,9):
            result=self.step(tr,f,cloud())
        confirmed=[s['id'] for s in result['tracks'] if s['confirmed']]
        self.assertTrue(confirmed)
        return confirmed[0]

    def test_recover_three_fresh_points_without_pooled_or_cluster_fallback(self):
        tr=self.setup_tracker()
        tid=self.confirmed(tr)
        t=7*.055+.23
        small=cloud(n=3)
        out=self.step(tr,50,small,t=t)
        state=next(s for s in out['tracks'] if s['id']==tid)
        self.assertEqual(state['association_kind'],'kalman_guided')
        self.assertEqual(state['display_state'],'fresh_weak')
        self.assertEqual(state['current_point_indices'],[0,1,2])
        self.assertEqual(state['status'],'object') # preserved support, NOT fresh motion
        self.assertEqual(out['assignment_diagnostics']['guided_matches'],1)
        self.assertEqual(out['assignment_diagnostics']['recovery_matches'],0)
        records=[dict(point_index=i,doppler_comp_m_s=-.8,is_mover=True)
                 for i in range(3)]
        selected=select_final_object_points(small,records,out['tracks'],include_nonmoving=True)
        self.assertEqual([p['point_index'] for p in selected],[0,1,2])
        self.assertTrue(all(p['display_state']=='fresh_weak' for p in selected))
        alert=AlertDecisionEngine(AlertSettings(min_range_m=3.5,min_current_points=3))
        decision=alert.update(t,50,out,imu_pose_available=True,capture_to_process_s=0)
        self.assertFalse(decision['alert_triggered'])

    def test_off_switch_reproduces_unmatched_prediction(self):
        tr=self.setup_tracker(guided=False)
        tid=self.confirmed(tr)
        out=self.step(tr,50,cloud(n=3),t=7*.055+.23)
        st=next(s for s in out['tracks'] if s['id']==tid)
        self.assertEqual(st['status'],'coasting')
        self.assertEqual(st['display_state'],'predicted_only')
        self.assertEqual(st['current_point_indices'],[])
        self.assertEqual(out['assignment_diagnostics']['guided_matches'],0)

    def test_far_noise_cannot_be_misattributed_to_existing_id(self):
        tr=self.setup_tracker()
        tid=self.confirmed(tr)
        out=self.step(tr,50,cloud(y=6.3,n=3),t=7*.055+.23)
        st=next(s for s in out['tracks'] if s['id']==tid)
        self.assertEqual(st['current_point_indices'],[])
        self.assertEqual(out['assignment_diagnostics']['guided_matches'],0)

    def test_weak_associated_measurement_visualized_without_moving_label(self):
        tr=self.setup_tracker()
        tid=self.confirmed(tr)
        tr.cfg.min_strong_observations=99
        out=self.step(tr,9,cloud(),t=8*.055)
        st=next(s for s in out['tracks'] if s['id']==tid)
        self.assertEqual(st['status'],'weak')
        self.assertEqual(st['display_state'],'fresh_weak')
        raw=cloud()
        recs=[dict(point_index=i,doppler_comp_m_s=-.8,is_mover=True) for i in range(len(raw))]
        selected=select_final_object_points(raw,recs,out['tracks'],include_nonmoving=True)
        self.assertEqual(len(selected),len(raw))
        self.assertTrue(all(p['status']=='weak' and p['display_state']=='fresh_weak' for p in selected))

    def test_does_not_birth_three_point_noise_or_near_zone(self):
        tr=self.setup_tracker()
        out=self.step(tr,1,cloud(n=3),t=0)
        self.assertEqual(out['tracks'],[])
        self.assertEqual(out['assignment_diagnostics']['guided_matches'],0)
        for f in range(2,9):
            out=self.step(tr,f,cloud(y=2.5),t=(f-1)*.055)
        self.assertEqual(out['tracks'],[])

    def test_no_motion_from_guided_points_even_with_synthetic_fast_doppler(self):
        tr=self.setup_tracker()
        tid=self.confirmed(tr)
        t=7*.055+.23
        # Even extreme Doppler in a sparse reassociation cannot imply verified motion.
        out=self.step(tr,50,cloud(n=3,dop=-2.8),t=t)
        st=next(s for s in out['tracks'] if s['id']==tid)
        self.assertEqual(st['association_kind'],'kalman_guided')
        self.assertNotEqual(st['status'],'moving')
        self.assertEqual(st['movement_method'],'none')

    def test_no_point_duplicates_on_guided_multi_track_scene(self):
        tr=self.setup_tracker()
        for f in range(1,9):
            out=self.step(tr,f,cloud(y=4.6,x=-1.0)+cloud(y=5.4,x=1.0))
        tids=[s['id'] for s in out['tracks'] if s['confirmed']]
        self.assertEqual(len(tids),2)
        sparse=cloud(y=4.6,x=-1.0,n=3)+cloud(y=5.4,x=1.0,n=3)
        out=self.step(tr,50,sparse,t=7*.055+.23)
        self.assertEqual(out['assignment_diagnostics']['guided_matches'],2)
        claimed=[]
        for st in out['tracks']:
            claimed.extend(st['current_point_indices'])
        self.assertEqual(sorted(claimed),list(range(6)))

    def test_last_real_pooled_anchor_bounds_prediction_drift(self):
        tr=self.setup_tracker()
        tid=self.confirmed(tr)
        # First short reacquisition is allowed; later guided-only updates
        # may not keep the object attached to unrelated noise indefinitely.
        anchor=7*.055
        for i in range(1,7):
            t=anchor+.23+(i-1)*.055
            out=self.step(tr,50+i,cloud(n=3),t=t)
        st=next((s for s in out['tracks'] if s['id']==tid),None)
        self.assertIsNotNone(st)
        self.assertNotEqual(st['association_kind'],'kalman_guided',
                            'guided-only updates must be capped by last pooled timestamp')

if __name__=='__main__': unittest.main()
