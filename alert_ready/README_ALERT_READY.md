# HooLetTheDogsOut — Alert-Ready Live Radar Detector (v2)

**Purpose:** A real-time **binary moving-object alert decision** for an AWR6843AOPEVM + BNO085 + Raspberry Pi 5 on a moving leash. Detection comes first; the optional web dashboard and long-term track IDs are *debugging tools*, not required for the product. **This package does not drive the haptic driver or motor yet.** The physical hardware is not wired/tested.

The algorithm **does not classify dogs**. A persistent cluster (`object_detected`) is not necessarily moving. An alert (`alert_triggered`) requires stronger, independently-moving evidence in front of the radar. When sensor motion cannot be compensated reliably, the system **abstains from alerting** (`UNVERIFIED`). This reduces some false positives but can create missed detections.

## What changed from the previous tracking add-on

1. New `alert_logic.py` makes an explicit **boolean** `alert_active` / integer `alert_signal` (0/1) and a **rising-edge** `alert_triggered` event. The latter is the future trigger for a **finite motor pulse**, not a command to hold the motor on forever.
2. The alert zone is **radar-relative**, so it follows the moving leash. Default: range **0.7–8 m**, **forward >0.5 m**, **lateral ±3.0 m**. There is **no hard-coded leash height** in this host alert zone.
3. Requires track confirmation (multiple frames), current-frame support, independent movement, fresh radar-derived ego-motion or a valid stationary IMU estimate, and usable IMU orientation. Requires **two consecutive moving frames** after the movement tracker confirms the object. These thresholds have not been experimentally optimized.
4. An alert turns off immediately when ego-motion quality is lost and automatically clears after **300 ms without radar processing**. Tracks are reset when ego-motion confidence changes; we do **not** match tracked objects through periods of unknown translation.
5. `alert_decisions.csv` records the per-frame binary decision and why. `alert_events.csv` records ON/OFF transitions. These are written without opening the dashboard. A terminal message also prints for each ON/OFF event.
6. `--no-dashboard` supports truly **headless operation** with the same tracking and detection processing. Default is to show an optional live browser panel that now includes the binary decision.
7. The original `pi_radar_imu_live.py`, `dog_radar_point_logger_v2.py`, `radar_live_dashboard.py`, `live_doppler.py`, `test_compensate/compensate.py`, `.cfg` and TI firmware are **not modified**.

## Install on Raspberry Pi

Place `HooLetTheDogsOut_AlertReady_v2.zip` in `~/HooLetTheDogsOut`, then:

```bash
cd ~/HooLetTheDogsOut
unzip HooLetTheDogsOut_AlertReady_v2.zip

# Installs/replaces ONLY the add-on modules, NOT the original acquisition scripts:
cp alert_ready/{pi_radar_imu_tracking.py,object_tracker.py,alert_logic.py,ti_target_decode.py,tracking_live_doppler.py,tracking_panel.py,replay_object_tracking.py,requirements-tracking.txt} .

./.venv/bin/python -m pip install -r requirements-tracking.txt
# BNO085 and serial libraries should already work in your original program.
./.venv/bin/python -m py_compile pi_radar_imu_tracking.py object_tracker.py alert_logic.py ti_target_decode.py tracking_live_doppler.py tracking_panel.py replay_object_tracking.py
./.venv/bin/python -m unittest discover -s alert_ready/tests -v
```

**Do not** replace or edit the existing radar config, TI firmware, BNO085 mounting-calibration code, or raw recording directories for this upgrade. Only one live radar application can open the CLI/data UART ports.

### A: Live with debugging dashboard

```bash
./.venv/bin/python pi_radar_imu_tracking.py \
  --cli /dev/ttyUSB0 --data /dev/ttyUSB1 \
  --cfg ./config04_AOP_8m.cfg \
  --out sessions/alert_test01 \
  --duration 0 --imu --imu-hz 25
```

Browser: `http://<PI-IP>:5000` (optional, on a computer/phone on the same network). No display needs to be attached to the Pi.

### B: Live without any dashboard

```bash
./.venv/bin/python pi_radar_imu_tracking.py \
  --cli /dev/ttyUSB0 --data /dev/ttyUSB1 \
  --cfg ./config04_AOP_8m.cfg \
  --out sessions/alert_headless01 \
  --duration 0 --imu --imu-hz 25 \
  --no-dashboard
```

`--duration 0` runs until Ctrl+C. Choose a **new** `--out` folder each run. Do not run both commands simultaneously. The console prints `ALERT ON` and `ALERT OFF` whenever the decision changes; it does not actuate hardware.

**Never use `--assume-stationary` while holding/walking the leash**; it makes a strong, invalid assumption about ego translation. On a moving leash, always use `--imu`. `--no-live-doppler` is intentionally rejected because the tracker needs ego compensation.

## Outputs: contract for future haptics

`shared.snapshot()['alert_decision']` (also returned from `/api/latest` when dashboard is enabled) contains:

```json
{
  "object_detected": true,
  "alert_active": true,
  "alert_signal": 1,
  "alert_triggered": true,
  "event": "ON",
  "state": "ALERT",
  "moving_track_ids": [4],
  "reason": "Persistent independently-moving track in forward zone"
}
```

`alert_triggered=true` is only one processed-frame update on the **rising edge**. In production, send that event to the haptic-driver module to request a fixed-duration pulse (e.g., driver-specific nonblocking pulse routine). **Do not drive a motor directly from the Pi GPIO or hold it high continuously.** A future adapter can be plugged into `TrackingLiveDoppler(..., on_alert_event=callback)`; **no callback or GPIO is enabled in this release**. Callbacks should be nonblocking; hardware control needs its own failure handling and driver testing.

A false decision or unverified motion is not a claim that the area is safe. When live radar frames stop, the watchdog transitions to `STALE` and clears `alert_active`/`alert_signal` (the `OFF` event is logged if needed).

Besides the original raw logs:

- `object_tracks.csv` — debug tracks, coordinates, point/frame support, status.
- `ti_targets.csv` — the existing TI firmware's targets, kept only as a benchmark.
- `alert_decisions.csv` — **every processed frame**, including object presence, binary alert, motion quality and capture-to-decision host lag.
- `alert_events.csv` — **only ON/OFF transitions**, future haptic integration interface.
- `live_ego.csv` — original motion-estimation source, quality and timing.

`alert_decisions.csv` is the primary validation artifact. A dashboard refresh rate must **not** be used to measure vibration latency.

## Offline test using previously recorded session

```bash
./.venv/bin/python replay_object_tracking.py sessions/doppler_test06 \
  --out-dir sessions/doppler_test06/alert_replay
```

Replay uses `frames.bin`, `frames.csv`, `imu.csv` and `live_ego.csv`. It writes `alert_decisions_replay.csv`, `tracking_summary.json`, and the previous tracker/TI benchmark CSV files. Replay evaluates decisions using recorded source timestamps, **not** real-time Pi CPU performance or physical alert latency. Do not use `--assume-stationary` unless the recording was *actually* from a fixed radar.

### What we actually tested

- 21 automatic tests, including DBSCAN/Hungarian/Kalman → alert integration on synthetic approaching/static targets, no IMU, bad source, stalls, cooldown, alert zone, and TI TLV parsing.
- Full offline replay: **11,774 frames, 133,888 points, one ON event** with default thresholds. Because the scene is not labeled (the operator recalls an empty room/TV and possibly walking past), that event **cannot be classified** as correct or false.
- Original live-ego capture had **7,981 `none`**, **3,181 `held`**, and **612 `radar`** source frames. Only fresh `radar` or `still` (with a valid IMU orientation) may trigger alerts. The full replay had **11,162 UNVERIFIED** frames. This conservative behavior can miss real movers and must be improved/validated before a field demo.
- We simulated the processing worker saving `object_tracks.csv`, `alert_decisions.csv`, `alert_events.csv` and `live_ego.csv` without a physical radar.
- **No tests on a real Pi+radar+haptic combination yet. No measured false-alarm rate, sensitivity, dog classification accuracy or 300 ms hardware alert latency.**

## Recommended validation, in order

1. **Fixed empty room** (60–120 s), no intentional moving objects. Count alert ON events per minute.
2. **Fixed stationary obstacles** (TV, chairs, wall), same duration. The detector should show `object_detected` but NOT `alert_triggered` for static clusters.
3. **Fixed single moving person**, at 2, 4, 6, and 8 m, walking toward and crossing the beam. Use timestamps/video to verify detection and latency.
4. **Moving leash, static scene**, walk and swing in view of furniture/walls. Check whether `UNVERIFIED` correctly suppresses spurious alerts. Diagnose the live-ego fit before relaxing alert thresholds.
5. **Moving leash + independent moving target**, then labeled dog trials. Quantify false alerts/min, missed targets, and time from target entering the radar region to the (later, physical) haptic pulse.

Thresholds can be changed in `AlertSettings` (`alert_logic.py`) and `TrackerSettings` (`object_tracker.py`), or with `--alert-lateral-m` and `--alert-moving-votes`. Do not tune them to an unlabeled session. Increasing confirmation/votes generally reduces some false alarms but increases misses/latency. No current settings are guaranteed to meet the proposed **300 ms** goal.

### Geometry, firmware, and sensor limitation

This code does not assume a static leash radar height. It uses per-frame IMU orientation and a limited integration of reliable radar-derived ego translation. The TI people-tracking firmware/config still uses stationary-mount parameters (`sensorPosition 2 0 15` in your config), so **TI's on-board target output is only a comparison**; its tracking is not treated as a definitive dog/object classifier. The host pipeline uses compressed point-cloud TLV `1020` directly. TI's target association TLV `1011` refers to the *previous frame*.

R_IMU_FROM_RADAR in `object_tracker.py` is currently `diag(-1,-1,+1)`, inherited from your November compensation code. If radar or IMU is repositioned on the leash, recalibrate/verify this transform. The BNO085 rotation-vector magnetometer may be disturbed by metal objects. Pi host UART/I²C receipt timestamps are not precise sensor-acquisition timestamps, which can affect rapidly moving sensors. Your previous experiment observed an accelerometer gravity magnitude different from 9.81 m/s²; validate stillness handling rather than forcing it to a new constant from a single recording.

**Next phase (after wiring):** add a hardware-specific, nonblocking finite-pulse haptic adapter and measure the full end-to-end alert latency. That change is intentionally not included here, because the driver model, power/wiring and the motor behavior have not been provided or tested.
