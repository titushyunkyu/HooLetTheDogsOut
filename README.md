# HooLetTheDogsOut v7: cluster AFTER ego-motion compensation

This revision changes the DATA FLOW. It does not change the TI firmware or the teammate's ego-motion algorithms.

## Actual live flow

`TI TLV 1020 raw points -> original live_doppler.LiveDoppler.process() -> compensated radial Doppler -> is_mover = abs(doppler_comp) > MOVER_MIN_SPEED -> DBSCAN -> Hungarian + Kalman -> alert_logic -> optional dashboard`

The exact `is_mover` field in `test_compensate/compensate.py` means **clear radial motion compared with the estimated ground frame**, not a guaranteed real object or universal background-noise label. It may still contain reflections or exclude sideways-moving dogs. The full offline script uses neighbors/future measurements, so its exact `points_compensated.csv` cannot be generated at the same instant as a live radar frame. This live code uses the existing **causal** `live_doppler.py` corrected Doppler values, with the same `MOVER_MIN_SPEED` threshold by default (`0.5 m/s` in the uploaded script). The offline script was NOT rewritten or silently replaced.

**Important:** If ego source is `none`, `held`, or `off`, or the IMU pose is missing, the frame is not eligible for new moving detections/alerts. That will reduce false positives but may also suppress real targets when the walking-radar compensation is unreliable. No classification accuracy or 300 ms physical vibration latency has been validated.

### What changed in code

- `postcomp_filter.py` (NEW): accepts the same-frame `LiveDoppler` entry. Restores the 3D coordinates, SNR and ORIGINAL raw-frame indices that are missing from the visual Doppler entry. Applies `is_mover` BEFORE DBSCAN. Fails closed on mismatch or untrusted ego status.
- `tracking_live_doppler.py` (UPDATED): runs the existing live compensation first, sends only the filtered points to `WorldObjectTracker`, and logs the post-compensation flag for every valid input point. **Does not run the ego-motion algorithm again.**
- `object_tracker.py` (UPDATED): accepts `doppler_already_compensated=True` so corrected radial velocities are never compensated a second time. `point_indices` continue to point to the raw same-frame radar points for highlighting. Added a separate `compensated_movers()` tracking preset because the filtered cloud is sparser than the raw cloud.
- `pi_radar_imu_tracking.py` (UPDATED): selects the new preset and has `--mover-threshold`, `--strict-tracking`, `--no-dashboard` options; keeps UART, IMU, logging, alert events, dashboard and TI target logs.
- `tracking_panel.py` (UPDATED): reports how many points survive compensation and filtering; raw points remain gray but are NOT input to clustering.
- `replay_postcomp_tracking.py` (NEW): replay the actual **stored causal `is_mover` flags** from a v7 session, without redoing the compensation calculation.
- `cluster_offline_compensated.py` (NEW): independently read your teammate's OFFLINE `points_compensated.csv`, respect its original `is_mover` values, and cluster its `x_w,y_w,z_w` points. This is an analysis utility, not a live alert pathway.

`alert_logic.py`, TI firmware, original `live_doppler.py` and `test_compensate/compensate.py` are unchanged. The haptic motor is still NOT connected.

## Installation

1. Transfer the ZIP to the Raspberry Pi and stop the old radar program (`Ctrl+C`).
2. In a terminal on the Pi:

```bash
cd ~/HooLetTheDogsOut
mkdir -p backup_tracking_v6
cp pi_radar_imu_tracking.py tracking_live_doppler.py object_tracker.py tracking_panel.py alert_logic.py backup_tracking_v6/
unzip HooLetTheDogsOut_PostCompTracking_v7.zip
cp compensated_tracking_v7/*.py .
cp compensated_tracking_v7/requirements-tracking.txt .
./.venv/bin/python -m pip install -r requirements-tracking.txt
./.venv/bin/python -m unittest discover -s compensated_tracking_v7/tests -v
```

Keep your already-working `dog_radar_point_logger_v2.py`, `radar_live_dashboard.py`, `live_doppler.py`, `config04_AOP_8m.cfg`, and `test_compensate/compensate.py` in their original places. Do not replace the teammate's compensation. The ZIP includes read-only/reference copies of these existing dependencies in `compensated_tracking_v7/reference_existing/` but installation does not overwrite them.

3. Live mode with the dashboard:

```bash
./.venv/bin/python pi_radar_imu_tracking.py \
  --cli /dev/ttyUSB0 \
  --data /dev/ttyUSB1 \
  --cfg ./config04_AOP_8m.cfg \
  --out sessions/postcomp_v7_01 \
  --duration 0 --imu --imu-hz 25
```

Open `http://<PI-IP>:5000` on a computer on the same network.

To be MORE restrictive on the POSTCOMPENSATION cloud, add `--strict-tracking` (this uses v7-specific thresholds; the old raw-cloud strict preset would starve the filtered tracker). To tune the pre-clustering filter:

```bash
  --mover-threshold 0.65
```

**A higher threshold discards slower and tangential motion.** Start with the teammate's original 0.5 m/s and compare labeled trials before increasing it. A low target velocity near 0.5 can appear intermittently due to Doppler quantization and estimation error.

Use `--no-dashboard` for headless operation. Do not run `--assume-stationary` on a leash that is moving. New output folders are required for each session.

## New audit files

`points_compensated_live.csv`: per-input-point `doppler_raw_m_s`, `doppler_comp_m_s`, and `is_mover` (1 means actually passed into DBSCAN, provided pose was valid). The fields `x_m,y_m,z_m` are **raw radar-relative coordinates**, intentionally retained for debugging; `doppler_comp_m_s` is ego-compensated.

`compensation_frames.csv`: frame-by-frame counts (`raw_points`, `compensated_points`, `mover_points`, `ego_trusted`) and reasons for suppression.

All previous logs remain (`points.csv`, `imu.csv`, `frames.bin`, `frames.csv`, `live_ego.csv`, `object_tracks.csv`, `alert_decisions.csv`, `alert_events.csv`, `ti_targets.csv`).

## Offline replay of a v7 recording (no hardware)

```bash
./.venv/bin/python replay_postcomp_tracking.py sessions/postcomp_v7_01 \
  --out-dir sessions/postcomp_v7_01/replay
```

This uses the stored post-compensation `is_mover` labels, rather than processing raw radar points again. `replay_object_tracking.py` in the package is from v6, retained only for legacy tests and **does not** represent v7's new input path; use `replay_postcomp_tracking.py` for v7 analysis.

## Using your teammate's full offline compensation outputs

First run your teammate's unchanged `test_compensate/compensate.py` as usual to generate `points_compensated.csv`. Then:

```bash
./.venv/bin/python cluster_offline_compensated.py \
  test_compensate/results/YOUR_SESSION/points_compensated.csv \
  --out test_compensate/results/YOUR_SESSION/offline_mover_clusters.csv
```

This reads **actual original offline `is_mover`**, clusters `x_w,y_w,z_w` and writes cluster counts/centroids. It does not drive the live alert or claim offline Kalman tracking.

## First useful controlled test

Use two labeled, repeatable trials: (1) stationary radar, empty room; (2) stationary radar, one approaching person. Compare `raw_points` to `mover_points` in `compensation_frames.csv` and inspect `alert_decisions.csv`. Then test moving radar with static room. Verify missed detections and false alerts rather than relying on how many gray dots remain on the display. The default strict flag is intentionally NOT enabled because it can drop sparse small targets.

## Verification status

Python syntax and 45 synthetic/unit tests pass in the development environment, including post-compensation selection, no double correction, index mapping, trusted-ego gates, empty-background filtering and a moving-person alert case. The actual Pi, UART, BNO085 and live dashboard have **not been physically tested** in this environment.
