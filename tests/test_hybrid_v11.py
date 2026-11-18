"""Hybrid spatial clustering: full object shape with sparse moving-Doppler seeds."""
import math
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from object_tracker import TrackerSettings, WorldObjectTracker
from postcomp_filter import extract_movers
from tracking_live_doppler import select_final_object_points, TrackingLiveDoppler
from radar_live_dashboard import SharedState
from alert_logic import AlertDecisionEngine, AlertSettings


def scene(frame, moving=True, bad_ego=False, isolated_motion=False):
    t = frame * .055
    # A compact person cluster with 26 points. Only 4 have large radial speed.
    person = [(.06*(i%5)-.12, 3.0-.7*t+.025*(i//5), .1, 0., 9.) for i in range(26)]
    background = [(-2+.07*(i%5), 2.2+.06*(i//5), 0., 0., 6.) for i in range(20)]
    lone = [(1.8, 5.1, 0., 0., 5.)]
    raw = person + background + lone
    comp=[]
    for i,p in enumerate(raw):
        if i in (0, 5, 10, 15) and moving:
            d = -.85
        elif i == 46 and isolated_motion:
            d = 1.2
        else:
            d = .02
        comp.append([p[0],p[1],d,1])
    entry={'src':'none' if bad_ego else 'still','comp':comp}
    return raw,entry


def frame_step(tracker, frame, moving=True, bad_ego=False, isolated_motion=False, include_nonmoving=True):
    t=frame*.055
    raw,entry=scene(frame,moving=moving,bad_ego=bad_ego,isolated_motion=isolated_motion)
    filt=extract_movers(raw,entry,threshold_m_s=.2)
    if filt.trusted:
        spatial=[(r['x_m'],r['y_m'],r['z_m'],r['doppler_comp_m_s'],raw[r['point_index']][4]) for r in filt.records]
        indices=[r['point_index'] for r in filt.records]
    else:
        spatial, indices=[],[]
    data=tracker.update(t,frame,spatial,quat=[0,0,0,1],ego_velocity=[0,0,0],
                        ego_source='still' if filt.trusted else 'none', point_indices=indices,
                        doppler_already_compensated=True, motion_seed_indices=filt.indices,
                        motion_gate_birth=True)
    final=select_final_object_points(raw,filt.records,data['tracks'],include_nonmoving=include_nonmoving)
    return raw,filt,data,final


class HybridV11Tests(unittest.TestCase):
    def _tracker(self):
        config=TrackerSettings.compensated_movers()
        config.max_range_m=10.
        return WorldObjectTracker(config)

    def test_dense_person_with_four_movers_displays_full_shape(self):
        tr=self._tracker()
        final=[]
        for f in range(12):
            raw,filt,data,final=frame_step(tr,f)
        self.assertEqual(filt.moving_count,4)
        self.assertGreaterEqual(len(final),20)
        self.assertEqual({p['point_index'] for p in final},set(range(26)))
        self.assertTrue(any(x['status']=='moving' for x in data['tracks']))
        self.assertTrue(all(p['point_index']<26 for p in final))

    def test_motionless_dense_background_does_not_birth_track(self):
        tr=self._tracker()
        for f in range(12):
            _,filt,data,final=frame_step(tr,f,moving=False)
        self.assertEqual(filt.moving_count,0)
        self.assertEqual(len(data['tracks']),0)
        self.assertEqual(final,[])

    def test_single_spurious_motion_reflection_not_enough(self):
        tr=self._tracker()
        for f in range(12):
            _,filt,data,final=frame_step(tr,f,moving=False,isolated_motion=True)
        self.assertEqual(filt.moving_count,1)
        self.assertEqual(len(data['tracks']),0)
        self.assertEqual(final,[])

    def test_untrusted_frame_cannot_start_track_or_display(self):
        tr=self._tracker()
        for f in range(6):
            _,filt,data,final=frame_step(tr,f,bad_ego=True)
        self.assertFalse(filt.trusted)
        self.assertEqual(data['tracks'],[])
        self.assertEqual(final,[])

    def test_no_double_compensation_on_radial(self):
        tr=self._tracker()
        for f in range(12):
            t=f*.055
            raw,entry=scene(f)
            filt=extract_movers(raw,entry,threshold_m_s=.2)
            spatial=[(r['x_m'],r['y_m'],r['z_m'],r['doppler_comp_m_s'],raw[r['point_index']][4]) for r in filt.records]
            out=tr.update(t,f,spatial,quat=[0,0,0,1],ego_velocity=[0.,-0.3,0.],
                          ego_source='radar',point_indices=[r['point_index'] for r in filt.records],
                          doppler_already_compensated=True, motion_seed_indices=filt.indices,
                          motion_gate_birth=True)
        moving=[s for s in out['tracks'] if s['status']=='moving']
        self.assertTrue(moving)
        self.assertAlmostEqual(moving[0]['radial_m_s'],-.85,places=2)

    def test_full_live_handoff_and_alert(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import numpy as np
        live=TrackingLiveDoppler(None,SharedState(),cluster_input='hybrid')
        live.C=SimpleNamespace(TIME_OFFSET_S=0.,MOVER_MIN_SPEED=.5)
        for f in range(13):
            t=time.monotonic()-2+f*.055
            raw,entry=scene(f)
            entry.update(frame_num=f,t=t,src='still',v=[0.,0.,0.],sigma_max_m_s=.05)
            with live.lock: live.entries.append(entry)
            live.imu_history.append((t,(0.,0.,0.,1.)))
            with patch('tracking_live_doppler.time.monotonic',return_value=t+.02):
                live._track_compensated_frame(t,f,raw,None)
        state=live.shared.snapshot()['object_tracking']
        self.assertEqual(state['cluster_input_mode'],'hybrid')
        self.assertEqual(state['mover_points'],4)
        self.assertEqual(state['spatial_input_points'],47)
        self.assertGreaterEqual(len(state['object_points']),20)
        self.assertEqual(state['frame_num'],12)

    def test_legacy_mode_still_supported(self):
        live=TrackingLiveDoppler(None,SharedState(),cluster_input='movers')
        self.assertEqual(live.cluster_input,'movers')
        with self.assertRaises(ValueError):
            TrackingLiveDoppler(None,SharedState(),cluster_input='wrong')

    def test_hybrid_missing_seed_indices_rejected(self):
        tr=self._tracker()
        with self.assertRaises(ValueError):
            tr.update(0.,1,[(0.,3.,0.,-.8,9.)],quat=[0,0,0,1],ego_velocity=[0,0,0],
                      ego_source='still',doppler_already_compensated=True,motion_gate_birth=True)

if __name__=='__main__': unittest.main()
