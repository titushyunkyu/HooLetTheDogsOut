"""v12: graceful IMU timing, stationary controlled reference, tracking continuity."""
import math
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from object_tracker import TrackerSettings, WorldObjectTracker
from tracking_live_doppler import TrackingLiveDoppler
from radar_live_dashboard import SharedState
from tracking_panel import build_live_dashboard


def points(y, moving=True):
    return [(.04*(i%5)-.08, y+.025*(i//5), .02, -.85 if i in (0,5,10,15) and moving else .01, 8.)
            for i in range(25)]


def solid_points(y):
    # Direct tracker call, all the returns agree with the Doppler motion.
    return [(.04*(i%5)-.08, y+.025*(i//5), .02, -.85, 8.) for i in range(25)]


class RobustV12Tests(unittest.TestCase):
    def test_stationary_reference_does_not_add_ego_velocity(self):
        live=TrackingLiveDoppler(None, SharedState(), compensation_mode='stationary-reference')
        live.C=SimpleNamespace(TIME_OFFSET_S=0.,MOVER_MIN_SPEED=.2)
        scene=points(3.,moving=True)
        for k in range(10):
            live.process(.055*k,k,scene)
        out=live.shared.snapshot()['object_tracking']
        self.assertEqual(out['compensation_mode'],'stationary_reference_zero_ego')
        self.assertEqual(out['mover_points'],4)
        self.assertEqual(len(out['compensation_debug_points']),25)
        self.assertTrue(out['compensation_trusted'])
        self.assertEqual(out['doppler_status'],'still')
        self.assertEqual(live.entries[-1]['v'],[0.,0.,0.])

    def test_quality_gap_preserves_spatial_support_but_not_old_doppler_votes(self):
        tracker=WorldObjectTracker(TrackerSettings.compensated_movers())
        for k in range(10):
            obs=tracker.update(.055*k,k,solid_points(3.-.85*.055*k),quat=[0,0,0,1],
                     ego_velocity=[0,0,0],ego_source='still',doppler_already_compensated=True)
        old_track=tracker.tracks[0]
        self.assertTrue(old_track.confirmed)
        self.assertTrue(any(o[2] for o in old_track.obs))
        tracker.update(.55,10,[],quat=[0,0,0,1],ego_velocity=None,ego_source='none',
                       doppler_already_compensated=True)
        self.assertTrue(tracker.tracks)
        self.assertTrue(any(o[4]>=3 for o in old_track.obs))
        self.assertFalse(any(o[2] for o in old_track.obs))
        for k in range(11,15):
            obs=tracker.update(.055*k,k,solid_points(3.-.85*.055*k),quat=[0,0,0,1],
                     ego_velocity=[0,0,0],ego_source='still',doppler_already_compensated=True)
        self.assertIn(1,[t['id'] for t in obs['tracks']])
        self.assertEqual(obs['track_reset_count'],0)

    def test_optional_displacement_gate_rejects_static_doppler_glints(self):
        cfg=TrackerSettings.compensated_movers()
        cfg.require_motion_displacement=True
        tr=WorldObjectTracker(cfg)
        for k in range(13):
            obs=tr.update(.055*k,k,solid_points(3.),quat=[0,0,0,1],ego_velocity=[0,0,0],
                          ego_source='still',doppler_already_compensated=True)
        self.assertTrue(any(t['confirmed'] for t in obs['tracks']))
        self.assertEqual(obs['moving_count'],0)
        self.assertFalse(any(t['motion_displacement_ok'] for t in obs['tracks']))

    def test_optional_displacement_gate_accepts_coherent_approach(self):
        cfg=TrackerSettings.compensated_movers()
        cfg.require_motion_displacement=True
        tr=WorldObjectTracker(cfg)
        for k in range(15):
            obs=tr.update(.055*k,k,solid_points(3.-.85*.055*k),quat=[0,0,0,1],
                          ego_velocity=[0,0,0],ego_source='still',doppler_already_compensated=True)
        self.assertTrue(any(t['status']=='moving' for t in obs['tracks']), obs['tracks'])

    def test_dashboard_predictions_clearly_labeled(self):
        h=build_live_dashboard()
        self.assertIn('predicted/coasting ID',h)
        self.assertIn('NOT a fresh detection',h)
        self.assertIn('age>0.25',h)

if __name__=='__main__':unittest.main()
