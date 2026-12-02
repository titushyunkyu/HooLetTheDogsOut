"""v15 tests: tentative Kalman ROI provides visible *real* point support, not confirmation or alert votes."""
import unittest
import numpy as np
from object_tracker import TrackerSettings, WorldObjectTracker
from tracking_live_doppler import select_final_object_points
from alert_logic import AlertDecisionEngine, AlertSettings


def cloud(y=5.8,x=-1., n=9,dop=-.8):
    return [(x+.018*(i%3-1),y+.023*(i//3-1),0.01*(i%3),dop,12.0) for i in range(n)]

class TentativeGuidedTests(unittest.TestCase):
    def setUp(self):
        self.settings=TrackerSettings.compensated_movers()
        self.settings.min_range_m=3.5
        self.settings.confirm_hits=8
        self.settings.min_strong_observations=8
        self.settings.history_s=.02
        self.settings.kalman_guided_recovery=True
        self.settings.tentative_guided_recovery=True

    def tracker(self): return WorldObjectTracker(self.settings, assume_stationary=True)

    def step(self,tr,frame,pts,t,seed=None):
        return tr.update(t,frame,pts,quat=[0,0,0,1],ego_velocity=[0,0,0],
                         ego_source='still',point_indices=list(range(len(pts))),
                         doppler_already_compensated=True,
                         motion_gate_birth=True,
                         motion_seed_indices=(list(range(len(pts))) if seed is None else seed))

    def born_candidate(self,tr):
        # history_s small so we need one short pair at same (but increasing) t
        self.step(tr,1,cloud(n=9),0.)
        out=self.step(tr,2,cloud(n=9),.01)
        self.assertEqual(len(out['tracks']),1)
        tid=out['tracks'][0]['id']; self.assertFalse(out['tracks'][0]['confirmed'])
        self.step(tr,3,cloud(n=9),.02)
        st=next(s for s in tr.tracks if s.id==tid)
        self.assertGreaterEqual(st.hits,2)
        return tid

    def test_sparse_two_point_recovery_preserves_tentative_no_confirm(self):
        tr=self.tracker(); tid=self.born_candidate(tr)
        prior_hits=next(s for s in tr.tracks if s.id==tid).hits
        out=self.step(tr,4,cloud(n=2),.09,seed=[0])
        state=next(s for s in out['tracks'] if s['id']==tid)
        self.assertEqual(state['association_kind'],'tentative_guided')
        self.assertEqual(state['display_state'],'tentative_fresh')
        self.assertFalse(state['confirmed'])
        self.assertEqual(state['status'],'candidate')
        self.assertEqual(state['current_point_indices'],[0,1])
        self.assertEqual(out['assignment_diagnostics']['tentative_guided_matches'],1)
        self.assertEqual(state['hits'],prior_hits) # guided-only measurements never increment confirmation hits
        rec=[dict(point_index=i,doppler_comp_m_s=-.8,is_mover=i==0) for i in range(2)]
        self.assertFalse(select_final_object_points(cloud(n=2),rec,out['tracks'],include_nonmoving=True))
        tentative=select_final_object_points(cloud(n=2),rec,out['tracks'],
                   include_nonmoving=True,include_tentative=True)
        self.assertEqual(len(tentative),2)
        self.assertTrue(all(p['display_state']=='tentative_fresh' for p in tentative))
        decision=AlertDecisionEngine(AlertSettings(min_range_m=3.5)).update(
                    .09,4,out,imu_pose_available=True,capture_to_process_s=0)
        self.assertFalse(decision['alert_triggered'])

    def test_not_follow_far_wall_or_without_motion_seed(self):
        for points,seeds in ((cloud(y=7.2,n=2),[0,1]),(cloud(n=2),[])):
            tr=self.tracker(); tid=self.born_candidate(tr)
            out=self.step(tr,4,points,.09,seed=seeds)
            state=next(s for s in out['tracks'] if s['id']==tid)
            self.assertEqual(state['current_point_indices'],[])
            self.assertEqual(out['assignment_diagnostics']['tentative_guided_matches'],0)

    def test_cannot_birth_or_persist_from_sparse_points(self):
        tr=self.tracker()
        for f in range(1,7):
            o=self.step(tr,f,cloud(n=2),.055*f,seed=[0,1])
            self.assertFalse(any(s['confirmed'] for s in o['tracks']))
            self.assertEqual(o['assignment_diagnostics']['tentative_guided_matches'],0)

    def test_baseline_switch_disables_tentative_and_confirmed_recovery(self):
        self.settings.kalman_guided_recovery=False
        tr=self.tracker(); tid=self.born_candidate(tr)
        out=self.step(tr,4,cloud(n=2),.09,seed=[0,1])
        state=next(s for s in out['tracks'] if s['id']==tid)
        self.assertEqual(state['status'],'coasting')
        self.assertEqual(out['assignment_diagnostics']['tentative_guided_matches'],0)

    def test_guided_updates_cannot_confirm_even_after_prior_strong_observations(self):
        tr=self.tracker(); tid=self.born_candidate(tr)
        initial=next(s for s in tr.tracks if s.id==tid).hits
        out=self.step(tr,4,cloud(n=2),.09)
        out=self.step(tr,5,cloud(n=2),.12)
        state=next(s for s in out['tracks'] if s['id']==tid)
        self.assertFalse(state['confirmed'])
        self.assertEqual(state['hits'],initial)
        self.assertEqual(out['assignment_diagnostics']['tentative_guided_matches'],1)
        out=self.step(tr,6,cloud(n=2),.15)
        self.assertEqual(out['assignment_diagnostics']['tentative_guided_matches'],0)

if __name__=='__main__':unittest.main()
