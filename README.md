# HooLetTheDogsOut

University of Virginia ECE capstone project in active development. The TI AWR6843AOPEVM radar, Raspberry Pi 5, and BNO085 IMU work together to detect independently moving objects ahead of a dog walker.

Radar and IMU measurements feed ego-motion compensation, hybrid DBSCAN clustering, Hungarian assignment, and a constant-velocity Kalman tracker. Hybrid clustering uses compensated motion seeds and includes low-Doppler points for spatial support. Kalman-guided recovery helps maintain confirmed and tentative tracks. Tentative recovery measurements support track continuity and display. Confirmation and new moving-alert evidence still require qualified observations.

## Set up Python

Run commands from the repository root. On macOS, use Python 3.11 and the desktop dependencies:

```bash
python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

On the Pi, use the Pi tracking dependencies and follow the [BNO085 wiring and I²C setup](README_IMU.md):

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements-tracking.txt
```

## Run live tracking on the Pi

Use the enhanced serial port for `--cli` and the standard serial port for `--data`. Adjust the example device paths for your Pi.

```bash
./.venv/bin/python pi_radar_imu_tracking.py \
  --cli /dev/ttyUSB0 --data /dev/ttyUSB1 \
  --cfg ./config04_AOP_8m.cfg \
  --duration 0 --imu --imu-hz 25 \
  --compensation-mode cached-lag --cluster-input hybrid \
  --mover-threshold 0.35 --min-object-range-m 3.5
```

Open `http://<PI-IP>:5000` on the same network for the streaming raw and tracked point views. Open `/debug` for pipeline diagnostics, or use `--no-dashboard` for headless operation. The example uses a 0.35 m/s compensated Doppler threshold. The default alert zone is the forward half of the 3.5–8 m 3D range band, spanning up to 8 m either side. The TI tracker boxes in `config04_AOP_8m.cfg` cover that span. In practice the radar's antenna field of view determines where it returns points. Reserve `--assume-stationary` for fixed-radar bench tests.

Live tracking runs in memory by default. To save a session, add `--record --out sessions/validation_01` and use a separate output directory for each capture. Recorded sessions include radar and IMU inputs, `points_compensated_live.csv` with raw and corrected Doppler and mover flags, `compensation_frames.csv` with per-frame counts and ego trust, and track, alert, and TI target logs. In hybrid mode, the mover flag identifies motion seeds within the spatial input.

## Replay a saved session

Run these commands from the repository root on macOS.

```bash
./.venv/bin/python replay.py --session detect_bico_1 --view live
./.venv/bin/python replay.py --session detect_bico_1 --view pipeline
./.venv/bin/python replay.py --session detect_sandy_1 --view live
./.venv/bin/python replay.py --session detect_sandy_1 --view pipeline
```

On Windows, create the virtual environment with `py -3.11 -m venv .venv` and install the desktop dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

```powershell
.\.venv\Scripts\python.exe replay.py --session detect_bico_1 --view live
.\.venv\Scripts\python.exe replay.py --session detect_bico_1 --view pipeline
.\.venv\Scripts\python.exe replay.py --session detect_sandy_1 --view live
.\.venv\Scripts\python.exe replay.py --session detect_sandy_1 --view pipeline
```

Both views default to `--speed 1`. Each command processes the recording, writes a self-contained HTML file under `replays/`, opens it in the browser, and exits. You can reopen either HTML file directly.

The live replay uses the Pi tracker and opens the two-panel dashboard with playback controls. It starts playing automatically. The six-stage pipeline player starts paused. In either replay, use the frame buttons or timeline to navigate, Space to toggle playback, and the arrow keys to step between frames.

Live radar and both replay views track objects out to 10 m so a confirmed approach can earn a motion vote before reaching the warning zone. A fresh in-zone observation is required to trigger the alert. The dashboards show a slice of the alert zone at radar height. Live replay uses the current 8 m forward radius and the recording's saved near cutoff when available.

## Replay a campaign recording

Six-stage replay uses the shared tracker and sweep helpers. It produces a self-contained HTML player that can be opened locally without sensors or a web server.

```bash
./.venv/bin/python ReplayPipeline_v1/replay_pipeline.py \
  --data-root ./campaign_data --case 42 --run 1 \
  --mode cached-lag --cluster-input hybrid \
  --mover-threshold 0.35 --min-object-range-m 3.5 \
  --out ./replays
```

Open `replays/C42R01_10292026_config_baseline.html`. Use `--open` to launch it automatically or `--list` to see available recordings. The [campaign plan](campaign_data/plan.json) describes the test cases, and the [manifest](campaign_data/test_manifest.csv) maps them to recording folders. Replay outputs and caches are generated locally.

For a looping raw-only inspection with top and side views, run `./.venv/bin/python replay_raw_dashboard.py sessions/detect_sandy_1`.

For earlier recordings, `replay_object_tracking.py` supports the older raw-session workflow. Use `replay_postcomp_tracking.py` to reuse a v7 session’s logged compensation frames and mover flags:

```bash
./.venv/bin/python replay_postcomp_tracking.py sessions/postcomp_v7_01 \
  --out-dir sessions/postcomp_v7_01/replay
```

## Run compensation analysis and tests

```bash
./.venv/bin/python test_compensate/compensate.py C42R01
./.venv/bin/python cluster_offline_compensated.py \
  test_compensate/results/C42R01_10292026/points_compensated.csv \
  --out test_compensate/results/C42R01_10292026/offline_mover_clusters.csv
./.venv/bin/python -m unittest discover -s tests -v
```

The compensation command generates the CSVs under `test_compensate/results/`. The offline clustering utility uses their `is_mover` flags and world-frame coordinates. The plotting tools in `test_compensate/` can generate images and animations from those CSVs. The suite includes four known failures inherited from the v13 baseline. Live CLI and automated checks can run without hardware. Physical Pi, UART, and IMU integration requires the device.

## Repository layout

| Path | Purpose |
|---|---|
| `pi_radar_imu_tracking.py`, `tracking_live_doppler.py` | Live acquisition and processing |
| `object_tracker.py`, `postcomp_filter.py`, `alert_logic.py` | Clustering, association, Kalman tracking, motion filtering, and warning decisions |
| `live_doppler.py`, `offline_window_compensation.py`, `test_compensate/` | Shared compensation, campaign analysis, and plotting |
| `tracking_panel.py`, `pipeline_diagnostic_panel.py`, `dashboard_rendering.py` | Live point views, diagnostics, and shared range guides |
| `replay.py`, `ReplayPipeline_v1/` | Recorded-session entry point and six-stage player |
| `TrackingSweep_v1/` | Campaign selection, compensation cache helpers, and [sweep instructions](TrackingSweep_v1/README_CAMPAIGN_RUNS.md) |
| `sessions/`, `campaign_data/` | Shared recordings, campaign plan, and capture metadata |
| `config04_AOP_8m.cfg`, `3D_People_Tracking/` | Live radar configuration and TI firmware reference files |
| `tests/` | Regression tests for the pipeline |
