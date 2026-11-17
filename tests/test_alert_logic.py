"""Tests for the binary haptic-ready decision boundary (no GPIO involved)."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alert_logic import AlertDecisionEngine, AlertSettings
from object_tracker import WorldObjectTracker


def track(**overrides):
    d = dict(id=1, status='moving', confirmed=True, distance_m=3., lateral_m=0.2,
             forward_m=2.9, points=12, current_points=7, recent_strong_observations=4, supporting_frames=4,
             hits=6, age_s=.3, measurement_age_s=0.)
    d.update(overrides)
    return d


def frame(tracks, source='radar'):
    return dict(quality=source, tracks=tracks)


class AlertTests(unittest.TestCase):
    def setUp(self):
        self.eng = AlertDecisionEngine()

    def step(self, n, tracks=None, *, source='radar', pose=True, lag=0):
        return self.eng.update(n*0.055, n, frame([track()] if tracks is None else tracks, source),
                               imu_pose_available=pose, capture_to_process_s=lag)

    def test_object_exists_but_no_vibration_for_stationary(self):
        for i in range(15):
            r = self.step(i, [track(status='object')])
            self.assertTrue(r['object_detected'])
            self.assertFalse(r['alert_active'])
            self.assertFalse(r['alert_triggered'])

    def test_single_noise_or_unconfirmed_cluster_not_an_object(self):
        for i in range(12):
            r = self.step(i, [track(confirmed=False, status='candidate', points=2)])
            self.assertFalse(r['object_detected'])
            self.assertFalse(r['alert_active'])

    def test_two_consecutive_verified_moving_frames_produce_one_pulse(self):
        triggered = []
        for i in range(12):
            r = self.step(i)
            if r['alert_triggered']:
                triggered.append(i)
        self.assertEqual(triggered, [3])
        self.assertTrue(r['alert_active'])
        self.assertEqual(r['total_alert_events'], 1)

    def test_requires_imu_and_fresh_ego_motion(self):
        for source, pose in [('radar', False), ('held', True), ('none', True), ('off', True)]:
            e = AlertDecisionEngine()
            for i in range(15):
                r = e.update(i*.055, i, frame([track()], source), imu_pose_available=pose)
                self.assertFalse(r['alert_active'])
                self.assertEqual(r['state'], 'UNVERIFIED')

    def test_outside_forward_corridor_never_triggers(self):
        for altered in [track(distance_m=8.5), track(lateral_m=3.2),
                        track(forward_m=-0.5), track(distance_m=0.4),
                        track(current_points=1), track(supporting_frames=2)]:
            e = AlertDecisionEngine()
            for i in range(12):
                r = e.update(i*.055, i, frame([altered]), imu_pose_available=True)
                self.assertFalse(r['alert_active'])

    def test_motion_votes_must_be_consecutive_for_first_activation(self):
        statuses = ['moving', 'object', 'moving', 'object', 'moving', 'object',
                    'moving', 'object', 'moving', 'object']
        for i, status in enumerate(statuses):
            r = self.step(i, [track(status=status)])
            self.assertFalse(r['alert_active'])

    def test_quality_gap_holds_previous_alert_but_does_not_start_new_pulses(self):
        for i in range(7):
            r = self.step(i)
        self.assertTrue(r['alert_active'])
        r = self.step(7, source='held')
        self.assertTrue(r['alert_active'])
        self.assertEqual(r['state'], 'HOLD_UNVERIFIED')
        self.assertFalse(r['alert_triggered'])
        transitions = []
        for i in range(8, 22):
            r = self.step(i, [], source='held')
            if r['event']:
                transitions.append(r['event'])
        self.assertFalse(r['alert_active'])
        self.assertEqual(transitions, ['OFF'])
        self.assertEqual(r['total_alert_events'], 1)

    def test_delayed_processing_fails_closed(self):
        for i in range(10):
            r = self.step(i, lag=.300)
            self.assertFalse(r['alert_active'])
            self.assertEqual(r['state'], 'UNVERIFIED')

    def test_no_radar_frames_activates_watchdog(self):
        for i in range(6):
            r = self.step(i)
        self.assertTrue(r['alert_active'])
        d = self.eng.expire(6*.055+.40)
        self.assertEqual(d['event'], 'OFF')
        self.assertFalse(d['alert_active'])
        self.assertEqual(d['state'], 'STALE')
        self.assertIsNone(self.eng.expire(6*.055+.50))

    def test_initial_start_and_headless_without_hardware(self):
        self.assertFalse(self.eng.latest['alert_active'])
        self.assertFalse(self.eng.latest['alert_triggered'])
        self.assertIsNone(self.eng.expire(1000.0))

    def test_cooldown_rejects_repeated_pulses(self):
        triggers = []
        for i in range(7):
            if self.step(i)['alert_triggered']:
                triggers.append(i)
        for i in range(7, 12):
            self.step(i, [])
        for i in range(12, 17):
            if self.step(i)['alert_triggered']:
                triggers.append(i)
        self.assertEqual(triggers, [3])  # second candidate is inside 0.8 s cooldown

    def test_full_tracker_to_alert_approaching_vs_stationary(self):
        """Use real DBSCAN/Hungarian/Kalman outputs, not mocked status labels."""
        def points(y, doppler):
            return [(0.025*(k%3-1), y+0.02*(k//3-1), 0.02*(k%2),
                     doppler, 12.0) for k in range(7)]
        for target, ego, source, expected in [
            ('fixed', [0,0,0], 'still', False),
            ('moving', [0,0,0], 'still', True),
            ('walk_toward_fixed', [0,-1,0], 'radar', False),
        ]:
            tracker, decider = WorldObjectTracker(), AlertDecisionEngine()
            fires = []
            for i in range(30):
                t = i*.055
                dist = 4-1.1*t if target=='moving' else 4-t if target=='walk_toward_fixed' else 4
                dop = -1.1 if target=='moving' else -1.0 if target=='walk_toward_fixed' else 0
                obs = tracker.update(t, i, points(dist,dop),
                                     quat=[0,0,0,1], ego_velocity=ego, ego_source=source)
                d = decider.update(t, i, obs, imu_pose_available=True)
                fires.append(d['alert_triggered'])
            self.assertEqual(sum(fires)>0, expected, target)
            self.assertLessEqual(sum(fires), 1)

    def test_stationary_bench_mode_is_explicit(self):
        e = AlertDecisionEngine()
        for i in range(8):
            r = e.update(i*.055, i, frame([track()], 'stationary_assumption'),
                         imu_pose_available=False)
        self.assertTrue(r['alert_active'])


if __name__ == '__main__':
    unittest.main()
