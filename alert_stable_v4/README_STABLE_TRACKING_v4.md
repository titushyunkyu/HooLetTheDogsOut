# HooLetTheDogsOut — Stable Object Tracking & Alert v4

This is an **experimental, live Raspberry Pi 5 software add-on**, replacing the v3 *tracking add-on* files only. It does not modify the TI firmware, your radar `.cfg`, your original `pi_radar_imu_live.py`, or your base `live_doppler.py`. It does not yet drive a haptic motor.

## Goal

Provide a *conservative binary moving-object alert* for the future leash vibration motor. The browser dashboard is optional instrumentation for debugging. Point clusters are **not** dog identifications, and the algorithm has not been validated on live physical hardware in this version.

## Specific changes from v3

1. **Track identity during a brief ego-motion outage:** Instead of deleting all tracks when the live estimate flips `radar` → `held/none`, preserve predicted IDs for up to 0.8 seconds. Do **not** update motion evidence or create any moving-object alert during unreliable ego motion. If the unverified interval exceeds 0.35 seconds, reset the inconsistent world tracks when reliable data resumes. Current-frame raw clusters remain visible throughout.
2. **Less permissive association:** Predicted Kalman position with covariance (Mahalanobis distance), 0.8 m hard maximum jump, and compatible compensated radial velocity. Avoid many-to-one associations with Hungarian assignment.
3. **More coherent clusters:** 0.42 m DBSCAN neighborhood, five pooled points, at least two measured frames and at least two points in the current frame. Current-frame median drives the position update, not the centroid of older pooled points; loose clusters and inconsistent Doppler motion evidence are rejected.
4. **Fewer ghost IDs:** Confirm only after four matches spanning at least 0.16 s. Limit new ID births to two per frame and live hypotheses to 16. Merge nearly identical hypotheses. Limits protect against noise bursts but can hide true targets in crowded scenes.
5. **Less jittery alerts:** Need two consecutive verified moving observations (plus existing confidence gates) to activate. Hold a previously active alert for up to 0.6 s after a brief missed observation, and use a 1.5 s re-trigger cooldown. This does **not** generate repeated ON triggers or new ON triggers without verified motion. A 0.3 s radar processing watchdog still clears the output when frames stop.
6. **Better diagnostics:** `COASTING`, `HOLD`, `HOLD_UNVERIFIED`, short ego-gap counters and rejected cluster counters appear in the dashboard; raw points and alert IDs are preserved for troubleshooting.

These settings are **unvalidated engineering starting values**, not measured false-positive rates or guarantees of <300 ms response. Stronger filtering can cause missed detections, especially for dogs at long range.

## Installation on Raspberry Pi

Upload `HooLetTheDogsOut_StableTracking_v4.zip` to `~/HooLetTheDogsOut` and run:

```bash
cd ~/HooLetTheDogsOut
unzip HooLetTheDogsOut_StableTracking_v4.zip

# Backup only the previous ADD-ON files if present.
mkdir -p tracking_v3_backup
for f in pi_radar_imu_tracking.py object_tracker.py alert_logic.py \
         tracking_live_doppler.py tracking_panel.py ti_target_decode.py \
         replay_object_tracking.py; do
  if [ -f "$f" ]; then cp -p "$f" tracking_v3_backup/; fi
done

# Replace add-on modules; retain original pi_radar_imu_live.py, radar decoder,
# base live_doppler.py, radar_live_dashboard.py, IMU code, config and recordings.
cp alert_stable_v4/{pi_radar_imu_tracking.py,object_tracker.py,alert_logic.py,tracking_live_doppler.py,tracking_panel.py,ti_target_decode.py,replay_object_tracking.py,requirements-tracking.txt} .
./.venv/bin/python -m pip install -r requirements-tracking.txt
./.venv/bin/python -m unittest discover -s alert_stable_v4/tests -v
```

In the Pi folder, `test_compensate/compensate.py`, `live_doppler.py`, `radar_live_dashboard.py` and `dog_radar_point_logger_v2.py` must still exist and work. The original program logs BNO085 quaternion/IMU data and radar packets as before.

Stop any previous radar process before starting a new one, because only one process should own `/dev/ttyUSB0`, `/dev/ttyUSB1`, and port 5000.

## Live operation WITH the debug dashboard

```bash
./.venv/bin/python pi_radar_imu_tracking.py \
  --cli /dev/ttyUSB0 \
  --data /dev/ttyUSB1 \
  --cfg ./config04_AOP_8m.cfg \
  --out sessions/stable_v4_01 \
  --duration 0 --imu --imu-hz 25
```

Open `http://<PI-IP>:5000/` from another machine on the same network. Use Ctrl+C to stop. Every `--out` folder must be new. Hard-refresh browser after upgrading.

Add `--no-dashboard` to run **headless** with the same alert logic and logs. `--assume-stationary` exists solely for a **genuinely fixed radar bench test** and must **never** be enabled on the moving leash.

## How to interpret behavior

- `ALERT ON` / `alert_triggered=True` — a verified moving track produced the one-time trigger event. The motor output is **not connected** yet. Do not treat `alert_active=True` as an instruction to hold the motor on indefinitely.
- `HOLD` / `HOLD_UNVERIFIED` — an *already ON* alert is temporarily latched so the display does not flicker on a single missed cluster. It will clear after 0.6 s without new verification, or sooner if the radar processing watchdog reports stale frames. No new trigger is generated during these holds.
- `OBJECT_ONLY` — an object candidate is persistent but does not qualify as an independently moving alert.
- `UNVERIFIED` — insufficient trusted IMU/ego-motion data; no new moving-object alert is permitted.
- `COASTING` track — estimated position from a prior match, with **no fresh object observation**. Do not confuse its marker with a fresh detection.
- `Raw clusters` — purely visual groups in the current radar frame, not alert-worthy targets.

`object_tracks.csv` links track IDs and `current_point_indices` to the current frame's raw `points.csv`; `alert_decisions.csv` includes `alert_active`, state, event and timestamp; `alert_events.csv` records ON and OFF transitions. `live_ego.csv` remains essential for diagnosing bad compensation and many `none`/`held` frames.

## Adjustments / tuning

Defaults are at the top of **`object_tracker.py`** in `TrackerSettings` and at the top of **`alert_logic.py`** in `AlertSettings`.

| Adjustable value | v4 default | Effect |
| --- | ---: | --- |
| `eps_m` | 0.42 m | Larger connects more radar points, including unrelated noise. |
| `min_points` | 5 | Larger reduces clusters but risks missing weak targets. |
| `gate_m` | 0.8 m | Tighter prevents ID jumps; too tight fragments tracks. |
| `lost_timeout_s` | 0.8 s | Track coast lifetime; not moving-evidence lifetime. |
| `max_cluster_spread_m` | 0.65 m | Rejects very loose spatial clusters. |
| `short_quality_gap_s` | 0.35 s | Reuse identity after short unknown ego-motion intervals; longer intervals reset tracks. |
| `clear_hold_s` | 0.6 s | How long an already ON alert persists without new verified motion. |
| `retrigger_cooldown_s` | 1.5 s | Suppresses vibration pulse repetition, even if the alert went OFF and back ON. |

A test with a real person should include timestamped video or operator event notes. First compare fixed-radar empty, fixed-radar walking person, moving-radar empty, and moving-radar walking person. Count false ON events *per minute* and correctly detected crossing events; also measure latency with an external timestamp method. Only relax thresholds after measuring missed detections. Avoid treating one unlabeled recording as accuracy validation.

## Offline replay

Run from the repository root against any session containing `frames.bin`, `frames.csv`, `imu.csv` and ideally `live_ego.csv`:

```bash
./.venv/bin/python replay_object_tracking.py sessions/your_existing_session \
  --out-dir sessions/your_existing_session/v4_replay
```

The `--assume-stationary` replay flag must only be used if you are **certain** the radar was truly stationary for the complete recording.

## Validation in this release

- Python syntax compiled; **29 unit tests passed**, including short dropouts, false-object/noise controls and no alert flicker.
- Full replay of the supplied `doppler_test06` file: 11,774 frames processed; v3 had 643 unique custom IDs, v4 had 114; both generated one ON transition. This is **not proof of better classification**: true targets might have been filtered out. Unlabeled capture, plus most frames lacking trusted ego-motion estimates, prevents accuracy validation.
- **Not verified on your physical Pi/radar/BNO085**, nor for 300 ms haptic latency. Haptic code/wiring deliberately not added.
