"""v8 regression checks: clean after-only scene, 10 m view, RAM-only mode."""
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# In the developer test sandbox, original project dependencies live one level up.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from tracking_panel import build_live_dashboard
from tracking_live_doppler import TrackingLiveDoppler, select_final_object_points
from object_tracker import TrackerSettings, WorldObjectTracker
from alert_logic import AlertSettings
from radar_live_dashboard import SharedState


class LiveDemoTests(unittest.TestCase):
    def test_two_plots_only_and_range_overlay(self):
        s = build_live_dashboard()
        self.assertEqual(s.count('<canvas '), 2)
        self.assertIn('id="before"', s)
        self.assertIn('id="after"', s)
        self.assertIn('const XM=10,YM=10', s)
        self.assertIn('drawAlertZone({ctx,x:xpx,y:ypx},zone,palette,YM)', s)
        self.assertIn("(o.object_points||[])", s)

    def test_after_only_fresh_confirmed_mover_points(self):
        raw=[(3,2,0,0,1),(0,3,0,-1,10),(.1,3,0,-1,10),
             (1,4,0,-1,10),(2,6,0,-1,10)]
        records=[dict(point_index=i,doppler_comp_m_s=-.9,is_mover=True) for i in range(1,5)]
        tracks=[
          dict(id=7,confirmed=True,status='moving',measurement_age_s=0.0,
               current_point_indices=[1,2,2]),
          dict(id=8,confirmed=False,status='candidate',measurement_age_s=0.0,
               current_point_indices=[3]),
          dict(id=9,confirmed=True,status='coasting',measurement_age_s=.055,
               current_point_indices=[4]),
        ]
        displayed=select_final_object_points(raw,records,tracks)
        self.assertEqual([p['point_index'] for p in displayed],[1,2])
        self.assertTrue(all(p['track_id']==7 for p in displayed))
        self.assertEqual(displayed[0]['xyz'],[0.0,3.0,0.0])

    def test_after_rejects_points_not_is_mover(self):
        raw=[(0,3,0,0,10)]
        records=[dict(point_index=0,doppler_comp_m_s=0,is_mover=False)]
        tracks=[dict(id=1,confirmed=True,status='object',measurement_age_s=0,
                     current_point_indices=[0])]
        self.assertEqual(select_final_object_points(raw,records,tracks),[])

    def test_tracker_can_keep_up_to_10m_but_alert_limit_8(self):
        tr=WorldObjectTracker(TrackerSettings.compensated_movers())
        tr.cfg.max_range_m=10.0
        self.assertEqual(tr.cfg.max_range_m,10.0)
        self.assertEqual(AlertSettings().max_range_m,8.0)
        for f in range(9):
            pts=[(0.02*(i%3),9.1-.05*f,0,-.9,12) for i in range(8)]
            res=tr.update(f*.055,f,pts,quat=[0,0,0,1],ego_velocity=[0,0,0],
                          ego_source='still',doppler_already_compensated=True)
        self.assertTrue(any(t['confirmed'] for t in res['tracks']))

    def test_memory_only_processing_without_any_files(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            shared=SharedState()
            live=TrackingLiveDoppler(None, shared)
            stop=threading.Event()
            def processed(*_args):
                stop.set()
            live.process=processed
            live.q.put((1.0,1,[(0,2,0,-1,10)]))
            C=SimpleNamespace(R_IMU_FROM_RADAR=[[1,0,0],[0,1,0],[0,0,1]],
                              STATIC_MIN=.1,STATIC_K=2.,SIGMA_D=.1,MODEL_SIGMA=.1)
            with patch.dict(sys.modules,{'compensate':C}):
                with patch('os.getcwd',return_value=str(folder)):
                    live.run(stop)
            self.assertEqual(list(folder.iterdir()),[])
            self.assertTrue(stop.is_set())

    def test_no_record_sink_does_not_open_a_file(self):
        import importlib
        with patch.dict(sys.modules,{'serial':SimpleNamespace()}):
            app=importlib.import_module('pi_radar_imu_tracking')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with app._open_if_recording(None,'frames.bin','wb') as f:
                f.write(b'packet')
            self.assertEqual(list(root.iterdir()),[])
    def test_full_main_without_record_creates_no_session(self):
        import importlib
        import io
        import time
        with patch.dict(sys.modules, {'serial':SimpleNamespace()}):
            app=importlib.import_module('pi_radar_imu_tracking')
        class FakePort:
            def __init__(self,*a,**k): pass
            def __enter__(self): return self
            def __exit__(self,*a): return False
            def reset_input_buffer(self): pass
            def write(self,data): return len(data)
        def fake_packets(_port,_stop_at):
            for i in range(5):
                time.sleep(.012)
                yield bytes([i+1])
        def fake_decode(packet):
            return int(packet[0]),1,0,True,[(0.,3.,0.,-1.,10.,3.,0.,0.)]
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            cfg=folder/'radar.cfg'; cfg.write_text('sensorStart\n')
            wouldbe=folder/'sessions'/'should_not_exist'
            argv=['demo','--cli','FAKE1','--data','FAKE2','--cfg',str(cfg),
                  '--out',str(wouldbe),'--duration','0',
                  '--assume-stationary','--host','127.0.0.1','--port','0']
            with patch.object(app.serial,'Serial',FakePort,create=True), \
                 patch.object(app,'packets_from_serial',fake_packets), \
                 patch.object(app,'decode_frame',fake_decode), \
                 patch.object(app,'send_configuration',lambda *_:None), \
                 patch.object(app,'parse_ti_target_tlvs',lambda *_:([],[],None)), \
                 patch('sys.argv',argv), patch.object(app.time,'sleep',lambda *_:None):
                app.main()
            self.assertEqual(app.LIVE.alert.cfg.approach_preview_range_m, 10.0)
            self.assertEqual(app.LIVE.shared.snapshot()['alert_zone'], {
                'min_range': 3.5, 'max_range': 8.0, 'min_forward': 0.0, 'max_lateral': 8.0,
            })
            self.assertFalse(wouldbe.exists())
            self.assertFalse((folder/'sessions').exists())
            self.assertEqual(sorted(p.name for p in folder.iterdir()),['radar.cfg'])


if __name__=='__main__': unittest.main()
