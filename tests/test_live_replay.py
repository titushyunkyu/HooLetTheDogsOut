"""Live replay can render its recorded tracker output from a local HTML file."""

import json
import re
import unittest

from replay import LiveReplayTimeline
from tracking_panel import build_live_dashboard


class LiveReplayTimelineTests(unittest.TestCase):
    @staticmethod
    def state(frame, *, tracked=False, alert=False):
        return {
            'frame_num': frame,
            'object_tracking': {
                'frame_num': frame,
                'frame_points': [[1, 5, 0, -1, 10]],
                'compensation_debug_points': [{'x_m': 1, 'y_m': 5}],
            } if tracked else None,
            'alert_decision': {'alert_active': alert},
        }

    def test_processed_frame_replaces_duplicate_warmup_frame_and_keeps_its_alert(self):
        timeline = LiveReplayTimeline()
        timeline.capture(0, self.state(1))
        timeline.capture(.1, self.state(2))
        timeline.capture(.2, self.state(2, tracked=True, alert=True))
        timeline.capture(.3, self.state(3, tracked=True))
        self.assertEqual([frame['t'] for frame in timeline.frames], [0, .2, .3])
        second = timeline.frames[1]['state']
        self.assertTrue(second['alert_decision']['alert_active'])
        self.assertEqual(second['object_tracking']['frame_points'], [[1, 5]])
        self.assertNotIn('compensation_debug_points', second['object_tracking'])

    def test_replay_embeds_frames_and_zone_and_escapes_recording_name(self):
        zone = dict(min_range=3.5, max_range=8, min_forward=.5, max_lateral=3)
        payload = dict(name='test</script>', speed=2, alert_zone=zone,
                       frames=[dict(t=0, state=self.state(1))], watchdog=[],
                       duration=1, final=self.state(1))
        html = build_live_dashboard(replay_data=payload)
        embedded = re.search(r'<script id="replay-data" type="application/json">(.*?)</script>', html)[1]
        self.assertEqual(json.loads(embedded), payload)
        self.assertNotIn('</script>', embedded)
        self.assertIn('data-view="replay"', html)
        self.assertIn('data-view="live"', build_live_dashboard())
