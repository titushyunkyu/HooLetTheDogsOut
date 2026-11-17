"""High-specificity lab preset: checks both suppression and expected missed targets."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from object_tracker import WorldObjectTracker, TrackerSettings
from alert_logic import AlertDecisionEngine, AlertSettings


def cloud(x,y,n,d):
    return [(x + .025*(i%4-1.5), y + .025*((i//4)%6-2.5),
             .025*(i%3-1),d,12.) for i in range(n)]

def strict_run(scene):
    tr = WorldObjectTracker(TrackerSettings.strict_lab())
    alert = AlertDecisionEngine(AlertSettings(min_pooled_points=12,
        min_current_points=12, min_recent_strong_observations=4))
    results=[]
    for i in range(40):
        t=i*.055
        ob=tr.update(t,i,scene(t),quat=[0,0,0,1],ego_velocity=[0,0,0],ego_source='still')
        a=alert.update(t,i,ob,imu_pose_available=True)
        results.append((ob,a))
    return results

class StrictLabTests(unittest.TestCase):
    def test_sparse_ghost_cannot_start_track(self):
        rows=strict_run(lambda t: cloud(-1+0.8*t,3,8,-.8))
        self.assertEqual(max(r['visible_track_count'] for r,_ in rows),0)
        self.assertFalse(any(d['alert_triggered'] for _,d in rows))

    def test_static_dense_cluster_can_be_object_but_no_alert(self):
        rows=strict_run(lambda t:cloud(0,3,18,0))
        self.assertTrue(any(d['object_detected'] for _,d in rows))
        self.assertFalse(any(d['alert_triggered'] for _,d in rows))

    def test_dense_approaching_cluster_does_alert(self):
        rows=strict_run(lambda t:cloud(0,3-t,18,-1))
        self.assertEqual(sum(d['alert_triggered'] for _,d in rows),1)
        self.assertTrue(any(a['status']=='moving' for r,_ in rows for a in r['tracks']))

    def test_lateral_doppler_free_movement_not_alerted_in_strict_mode(self):
        # Intentional sensitivity tradeoff: trajectory-only motion is suppressed.
        rows=strict_run(lambda t:cloud(-1+t,3,18,0))
        self.assertFalse(any(d['alert_triggered'] for _,d in rows))

    def test_same_track_rearm_lockout(self):
        eng=AlertDecisionEngine(AlertSettings(same_track_retrigger_s=5.0,
                 clear_hold_s=.30, retrigger_cooldown_s=.1))
        tr=dict(id=8,status='moving',confirmed=True,distance_m=3,
                lateral_m=0,forward_m=3,points=30,current_points=18,
                supporting_frames=4,hits=12,age_s=.5,measurement_age_s=0,
                recent_strong_observations=8)
        triggers=[]
        for i in range(110):
            t=.055*i
            # Three separate bursts of verified target evidence, same ID.
            visible=(i<12 or 30<=i<42 or 105<=i<110)
            d=eng.update(t,i,dict(quality='radar',tracks=[tr] if visible else []),imu_pose_available=True)
            if d['alert_triggered']: triggers.append(i)
        self.assertEqual(len(triggers),2, triggers)
        self.assertLess(triggers[0],12)
        self.assertGreaterEqual(triggers[1],105)

if __name__ == '__main__': unittest.main()
