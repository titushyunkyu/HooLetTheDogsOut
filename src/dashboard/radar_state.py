"""Thread-safe state shared by the radar, IMU, and dashboards."""

import threading
import time


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = dict(running=False, error=None, frame_num=None, points=[],
                          total_frames=0, total_points=0, invalid_frames=0,
                          missing_frames=0, updated_monotonic_ns=None)

    def update(self, **kwargs):
        with self.lock:
            self.state.update(kwargs)

    def frame(self, frame_num, points, invalid, missing):
        with self.lock:
            state = self.state
            state['running'] = True
            state['frame_num'] = frame_num
            state['points'] = [[round(x, 4) for x in p[:5]] for p in points]
            state['total_frames'] += 1
            state['total_points'] += len(points)
            state['invalid_frames'] = invalid
            state['missing_frames'] = missing
            state['updated_monotonic_ns'] = time.monotonic_ns()

    def snapshot(self):
        with self.lock:
            return dict(self.state)
