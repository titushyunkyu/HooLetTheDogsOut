"""python -m unittest discover -s tests -v (run from add-on directory)"""
import math
from pathlib import Path
import sys
import struct
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from object_tracker import WorldObjectTracker, TrackerSettings, clusters_dbscan
from ti_target_decode import parse_ti_target_tlvs
from replay_object_tracking import packets_from_file, decode_points


def cloud(x, y, d=0.0, n=7):
    # Nearby points from a simulated compact target (not random noise).
    return [(x+0.025*(i%3-1), y+0.02*(i//3-1), 0.02*(i%2), d, 12.)
            for i in range(n)]

class UnitTests(unittest.TestCase):
    def test_dbscan_does_not_cluster_isolated_points(self):
        P = np.array([[0, 1, 0], [2, 3, 1], [4, 5, 2]])
        self.assertEqual(clusters_dbscan(P, 0.5, 3), [])

    def test_stationary_cluster_not_moving(self):
        tr = WorldObjectTracker()
        statuses = []
        for f in range(18):
            out = tr.update(f*.055, f, cloud(0, 3, d=0),
                            quat=[0,0,0,1], ego_velocity=[0,0,0], ego_source='still')
            statuses.extend(t['status'] for t in out['tracks'])
        self.assertIn('object', statuses)
        self.assertNotIn('moving', statuses)

    def test_approaching_independent_target_detected(self):
        tr = WorldObjectTracker()
        statuses = []
        for f in range(20):
            t=f*.055
            out=tr.update(t, f, cloud(0, 4.0 - 0.8*t, d=-0.8),
                          quat=[0,0,0,1], ego_velocity=[0,0,0], ego_source='still')
            statuses.extend(x['status'] for x in out['tracks'])
        self.assertIn('moving',statuses)

    def test_unreliable_ego_never_claims_movement(self):
        tr = WorldObjectTracker()
        statuses = []
        for f in range(20):
            t=f*.055
            out=tr.update(t, f, cloud(0, 4.0-1.0*t, d=-1),
                          quat=[0,0,0,1], ego_velocity=[0,0,0], ego_source='none')
            statuses.extend(x['status'] for x in out['tracks'])
        self.assertNotIn('moving',statuses)
        # Without any trustworthy ego motion from the start, only raw single-frame
        # clusters are displayed; no world-track identity or moving claim is made.
        self.assertGreater(out['raw_cluster_count'], 0)

    def test_walker_toward_stationary_target_not_moving(self):
        # With identity IMU quaternion and IMU board flipped in XY,
        # the world-referenced ego velocity (from live_doppler) is -Y.
        tr = WorldObjectTracker()
        statuses = []
        for f in range(20):
            t=f*.055
            out=tr.update(t, f, cloud(0, 4.0-1.0*t, d=-1),
                          quat=[0,0,0,1], ego_velocity=[0,-1,0], ego_source='radar')
            statuses.extend(x['status'] for x in out['tracks'])
        self.assertIn('object',statuses)
        self.assertNotIn('moving',statuses)

    def test_stationary_object_during_pure_rotation(self):
        # The radar rotates about its antenna, so static objects move in its
        # local point cloud, but should remain stationary in a levelled frame.
        from scipy.spatial.transform import Rotation
        tr = WorldObjectTracker()
        statuses = []
        for f in range(23):
            t = f*0.055
            theta = 0.5*t  # 0.5 rad/s yaw
            q = Rotation.from_euler('z', theta).as_quat()
            # For fixed world target at (0,3), radar axes rotate by theta;
            # first-frame axis flip in the IMU mount is corrected by yaw_align.
            x = 3*np.sin(theta)
            y = 3*np.cos(theta)
            out = tr.update(t, f, cloud(x, y, d=0),
                            quat=q, ego_velocity=[0,0,0], ego_source='still')
            statuses.extend(a['status'] for a in out['tracks'])
        self.assertIn('object', statuses)
        self.assertNotIn('moving', statuses)

    def test_ti_target_112_byte_decoding(self):
        magic=b'\x02\x01\x04\x03\x06\x05\x08\x07'
        target = struct.pack('<I27f', 17, 1.,2.,3., 0.5,0.,-0.5,
                             0.,0.,0., *([0.]*16), 3., 0.9)
        # 40 header + 8 TLV + 112 bytes -> 160 exactly.
        packet = struct.pack('<8s8I',magic,1,160,0,1,0,0,1,0) + struct.pack('<II',1010,112) + target
        self.assertEqual(len(packet),160)
        targets, pids, present = parse_ti_target_tlvs(packet)
        self.assertEqual(len(targets),1)
        self.assertEqual(targets[0].tid,17)
        self.assertAlmostEqual(targets[0].vx,0.5)
        self.assertAlmostEqual(targets[0].confidence,0.9,places=5)

    def test_parses_uploaded_binary_if_present(self):
        path=Path('/mnt/data/frames.bin')
        if not path.exists():
            self.skipTest('sample capture not available')
        p=next(packets_from_file(path))
        # Packet sample varies between sessions: compare to the frame header, not a hardcoded count.
        self.assertEqual(len(decode_points(p)), struct.unpack_from('<I', p, 28)[0])
        self.assertEqual(parse_ti_target_tlvs(p)[0],[])

if __name__=='__main__':
    unittest.main()
