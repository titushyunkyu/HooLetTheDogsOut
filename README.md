# HooLetTheDogsOut

This project uses a TI AWR6843AOPEVM radar, Raspberry Pi 5, and BNO085 IMU to track independently moving objects ahead of a dog walker. It compensates for the walker’s motion, clusters radar returns, and tracks objects with a Kalman filter. The dashboard shows when the software would issue a warning.

[Watch the 3-minute demo](https://drive.google.com/file/d/1ax74LwS5ZPtJeNagrsImQw4sVAzil5lf/view?usp=sharing)

## Repository structure

- `src/pi_radar_imu_tracking.py` runs live capture and tracking on the Pi. `src/radar_uart.py` sends the radar config and decodes incoming packets.
- `src/tracking_live_doppler.py` ties motion correction, tracking, and alerts together. `src/ego_motion.py` estimates the radar’s own motion, and `src/offline_window_compensation.py` uses a short window of frames to correct Doppler.
- `src/object_tracker.py` clusters points and keeps track IDs across frames. `src/alert_logic.py` decides when a moving track should trigger a warning.
- `src/replay.py` opens saved sessions. In `src/replay_pipeline/`, `sources.py` lines up radar and IMU samples and `export.py` builds the standalone HTML replay.
- `src/dashboard/` contains the tracking view (`tracking_panel.py`), live pipeline diagnostics (`pipeline_diagnostic_panel.py`), and offline pipeline player (`player.html`).
- `sessions/` and `campaign_data/` hold the raw captures. `videos/` holds the two radar point-cloud videos.
- `requirements.txt` lists the replay dependencies. `requirements-tracking.txt` adds the Pi sensor libraries.

## Set up Python

Run commands from the repository root with Python 3.11 or newer. For offline replay on macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On Windows, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. Use that same Python executable for the replay commands below.

On Raspberry Pi OS, install with `.venv/bin/python -m pip install -r requirements-tracking.txt` and follow the [Pi and sensor setup guide](README_IMU.md).

## Live tracking

Run this command on the Pi. Replace the example serial device paths with the Enhanced CLI and Standard Data ports listed by `.venv/bin/python -m serial.tools.list_ports -v`.

```bash
.venv/bin/python src/pi_radar_imu_tracking.py \
  --cli /dev/ttyUSB0 --data /dev/ttyUSB1 \
  --cfg radar_aop_8m.cfg --duration 0 --imu --imu-hz 25 \
  --compensation-mode cached-lag --cluster-input hybrid \
  --mover-threshold 0.35 --min-object-range-m 3.5
```

| View | URL on the same network |
| --- | --- |
| Live dashboard | `http://<PI-IP>:5000/` |
| Live pipeline diagnostics | `http://<PI-IP>:5000/debug` |

Add `--record --out sessions/new_capture` to save the raw input and tracking logs. Use a fresh output directory for each capture. Add `--no-dashboard` to run headless. Stop with Ctrl+C.

## Offline replay

Both views can use the same saved tracking session. No radar, Pi, or internet connection is required.

```bash
.venv/bin/python src/replay.py --session detect_bico_1 --view live
.venv/bin/python src/replay.py --session detect_bico_1 --view pipeline
```

The live dashboard starts playback automatically. The six-stage pipeline player starts paused. Use Space to play or pause and the arrow keys to step through frames. Each command opens a self-contained HTML file under `replays/` that you can reopen directly. The `detect_sandy_1` recording is another example for both views.

Play a campaign run in the six-stage pipeline with its case and repetition numbers:

```bash
.venv/bin/python -m src.replay_pipeline.export --case 42 --run 1 --open
```

Use `--list` to find available runs. Fixed-radar campaign runs with missing or unreadable IMU data use the stationary reference by default. The [campaign plan](campaign_data/plan.json) describes the scenarios, and the [manifest](campaign_data/test_manifest.csv) maps cases and repetitions to recording folders.

## Recordings

- The two MP4s show 3D radar point-cloud recordings from campaign runs [C41R01](videos/C41R01_3d.mp4) and [C45R01](videos/C45R01_3d.mp4).
- [Campaign captures](campaign_data/) and [sessions](sessions/) contain original UART frames, point and frame CSVs, IMU samples where available, and capture settings. Earlier bench sessions are preserved as data evidence. The final `detect_*` sessions and `dog_still_run3` use the current capture format. The `detect_bico_2` and `detect_sandy_corner_2` attempts contain IMU samples only. For radar replay, use `detect_bico_3` and `detect_sandy_corner_3`.
