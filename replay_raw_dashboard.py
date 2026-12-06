
import argparse
import csv
import threading
import time
import webbrowser
from collections import defaultdict
from http.server import ThreadingHTTPServer
from pathlib import Path

from radar_live_dashboard import SharedState, make_handler

parser = argparse.ArgumentParser()
parser.add_argument("session")
parser.add_argument("--port", type=int, default=5051)
parser.add_argument("--fps", type=float, default=1000 / 55)
args = parser.parse_args()

path = Path(args.session) / "points.csv"
frames = defaultdict(list)

with path.open(newline="") as f:
    for row in csv.DictReader(f):
        frame = int(row["frame_num"])
        frames[frame].append([
            float(row[k]) for k in (
                "x_m", "y_m", "z_m",
                "doppler_m_s", "snr_ti_units"
            )
        ])

if not frames:
    raise SystemExit(f"No radar points found in {path}")

state = SharedState()
ordered = sorted(frames)

def playback():
    while True:
        for frame in ordered:
            state.frame(frame, frames[frame], 0, 0)
            time.sleep(1 / args.fps)

threading.Thread(target=playback, daemon=True).start()

url = f"http://127.0.0.1:{args.port}"
print(f"Replaying {path}")
print(f"Open {url}")
print("Ctrl+C to stop")

webbrowser.open(url)
ThreadingHTTPServer(
    ("127.0.0.1", args.port),
    make_handler(state)
).serve_forever()
