"""Regression tests for v5 sparse-glint rejection and motion policy."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from object_tracker import WorldObjectTracker
from alert_logic import AlertDecisionEngine


def cloud(x, y, n, dop):
    return [(x + 0.025*(k%3-1), y + 0.025*(k//3-1),
             0.02*(k%2), dop, 12.0) for k in range(n)]


def run_scene(scene, count=30):
    tr, dec = WorldObjectTracker(), AlertDecisionEngine()
    events, states = [], []
    for f in range(count):
        t = f * .055
        r = tr.update(t, f, scene(t), quat=[0,0,0,1],
                      ego_velocity=[0,0,0], ego_source='still')
        d = dec.update(t, f, r, imu_pose_available=True)
        if d['alert_triggered']:
            events.append((f, d['moving_track_ids']))
        states.append((r,d))
    return events, states


class ClutterV5Tests(unittest.TestCase):
    def test_three_point_ghost_moving_spatially_does_not_alert(self):
        # This scenario caused a false ON at frame 6 under the v4 tracker.
        events, states = run_scene(lambda t: cloud(-1+1.2*t, 3., 3, 0.))
        self.assertEqual(events, [])
        self.assertEqual(sum(d['object_detected'] for _,d in states), 0)

    def test_static_dense_return_can_be_object_but_not_moving(self):
        events, states = run_scene(lambda t: cloud(0, 3., 10, 0.))
        self.assertEqual(events, [])
        self.assertTrue(any(d['object_detected'] for _,d in states))

    def test_approaching_object_triggers_within_synthetic_300ms(self):
        events, _ = run_scene(lambda t: cloud(0., 4.-t, 8, -1.0))
        self.assertEqual(len(events), 1)
        self.assertLessEqual(events[0][0]*.055, .3)

    def test_dense_lateral_mover_is_eventually_recognized(self):
        # Latency is expected to be slower for tangential motion than Doppler.
        def lateral(t):
            x = -1 + 1.2*t
            radial = (x / (x*x+9.)**.5)*1.2
            return cloud(x, 3., 10, radial)
        events, states = run_scene(lateral)
        self.assertEqual(len(events),1)
        self.assertGreaterEqual(events[0][0], 5)
        self.assertTrue(any(track['movement_method']=='trajectory'
                            for r,_ in states for track in r['tracks']))

    def test_unverified_ego_cannot_alert(self):
        tr, dec = WorldObjectTracker(), AlertDecisionEngine()
        for f in range(30):
            t=f*.055
            r=tr.update(t,f,cloud(0,4-t,10,-1.),quat=[0,0,0,1],
                        ego_velocity=[0,0,0],ego_source='none')
            d=dec.update(t,f,r,imu_pose_available=True)
            self.assertFalse(d['alert_triggered'])

if __name__=='__main__': unittest.main()
