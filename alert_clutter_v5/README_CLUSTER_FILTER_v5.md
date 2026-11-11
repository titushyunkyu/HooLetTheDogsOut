# HooLetTheDogsOut — Cluster Filtering / Alert Stability v5

This **experimental** update is based on the uploaded November 11, 2026 session. It reduces *weak, sparse reflection hypotheses* being treated as objects or as independent motion. It does **not** identify dogs/people or guarantee a false-alarm rate. The existing acquisition/IMU and TI firmware are unchanged; the motor is **not** controlled.

## What caused the specific suspicious alerts

The previous tracker used pooled points from 0.17 seconds and accepted only **two** current-frame points for a candidate. It classified a track as moving if either compensated Doppler or position-based displacement indicated motion. At frame 2105, track #154 was labelled moving at about 0.95 m/s, although only **three** points were associated in that frame and its radial estimate was only about **+0.07 m/s**. At 2105 the run was alerting from #154; several other hypotheses had no current point evidence (COASTING). This is evidence of a false-*hypothesis* mechanism, not proof of the true cause of each radar return. Multipath, walls/floor, sidelobes, and genuinely moving objects can all generate returns.

## Changes

- `object_tracker.py`: current-frame minimum increased from 2 to **3** for tentative candidates. Object confirmation now requires at least **three** observations with **six** fresh points each within the last 0.40 s. Weak returns remain visible if enabled, but may not become alerting objects. Once a track becomes confirmed, its ID is retained through brief weak readings; `support_quality` shows whether evidence is currently strong. Doppler motion requires recent well-supported frames; trajectory-only motion uses measured-position linear regression over several well-supported frames, not just Kalman velocity or arbitrary cluster-centre displacement.
- `alert_logic.py`: requires at least **six** current-frame points and **three** recent strong observations before generating an alert. Existing hold/cooldown/watchdog behavior is unchanged.
- `tracking_panel.py`: dashboard defaults to showing well-supported objects rather than every coasting/tentative hypothesis. Check **Show tentative / weak / coasting tracks** to see all internal hypotheses for debugging. Raw points and yellow single-frame clusters remain visible; they are not verified objects. The dashboard still has the main ALERT ON/OFF lamp.
- `tests/test_clutter_v5.py`: regression cases for weak moving ghosts, static clusters, approaching targets, lateral movers, and unavailable ego-motion.

## Install on Raspberry Pi, from your working v4 repository

Stop the old radar application (`Ctrl+C`) first. Transfer `HooLetTheDogsOut_ClusterFilter_v5.zip` into `~/HooLetTheDogsOut/`.

```bash
cd ~/HooLetTheDogsOut
unzip HooLetTheDogsOut_ClusterFilter_v5.zip
mkdir -p tracking_v4_backup
cp object_tracker.py alert_logic.py tracking_panel.py tracking_v4_backup/
cp alert_clutter_v5/object_tracker.py alert_clutter_v5/alert_logic.py \
   alert_clutter_v5/tracking_panel.py .
./.venv/bin/python -m unittest discover -s alert_clutter_v5/tests -v
```

The main `pi_radar_imu_tracking.py` program does **not** need replacing for this incremental update. The three files above are the actual changed runtime modules. The ZIP also contains the full v4 bundle, a replay tool, and tests for reference.

Run the **same live command** as before, but choose a new recording folder:

```bash
./.venv/bin/python pi_radar_imu_tracking.py \
 --cli /dev/ttyUSB0 --data /dev/ttyUSB1 \
 --cfg ./config04_AOP_8m.cfg \
 --out sessions/cluster_filter_v5_01 --duration 0 --imu --imu-hz 25
```

Open `http://<PI-IP>:5000`, hard refresh the page. Before wiring a vibration motor, verify no spurious alert transitions while one person is standing still, then test walking toward/away and lateral movement. All logs still go to the normal session directory.

## Offline replay against your provided capture

The shipped `replay_object_tracking.py` accepts a session folder containing `frames.bin`, `frames.csv`, `imu.csv`, and `live_ego.csv`. It uses recorded host timestamps and ego estimates, not a fresh physical hardware capture. Example:

```bash
./.venv/bin/python alert_clutter_v5/replay_object_tracking.py sessions/your_recording \
 --out-dir sessions/your_recording/v5_replay
```

On the provided 2,386-frame recording, unmodified v4 replay produced **10** alert-on events, while v5 produced **7**. Specific v4 alert at frame **2105** was suppressed in v5 replay. The capture lacks per-frame ground truth, so counts cannot establish false-positive rate, precision or recall. Stricter filtering can miss real sparse targets, especially small dogs at long range. This is an interim conservative setting, **not validated at 8 m**.

Synthetic approaching-target alert occurs at 0.275 s under an ideal 55 ms frame cadence; simulated purely lateral motion alerts later (~0.385 s). Actual hardware timing including vibration is not measured, and the proposed 300 ms target is not yet achieved for all scenarios.

## Tuning and limitations

In `object_tracker.py -> TrackerSettings`:
- `min_fresh_points_for_object=6`: lower (e.g., 4–5) only after you collect labeled sparse-dog trials; raises false alarm risk.
- `min_strong_observations=3`: number of strong frame observations in 0.40 s needed to claim a supported object.
- `min_trajectory_points=7`, `min_trajectory_observations=5`: strict trajectory-only motion. These intentionally suppress moving-looking weak glints but can miss tangential targets.
- `min_trajectory_displacement_m=0.30`, `max_trajectory_residual_m=0.12`: required actual trajectory movement and straight-line consistency.

In `alert_logic.py -> AlertSettings`:
- `min_current_points=6`, `min_recent_strong_observations=3` must not be made inconsistent with the tracker settings.
- `clear_hold_s=0.60`, `retrigger_cooldown_s=1.50` affect vibration-trigger behavior. They don't prove the moving-object decision.

Some stationary radar objects are **real reflectors** (walls, monitor, floor) and not noise. A persistent radar cluster cannot be assumed to be a person or dog. A real dog at 8 m may produce few points, so evaluate against labeled video/notes and distance-stratified trials before deployment.

The config has `sensorPosition 2 0 15` (fixed mounting assumption in the TI on-chip people tracker). That may not match leash motion; the custom Python tracker does not rely on a fixed 2 m mounting height, but TI onboard tracks should not be treated as ground truth. **Do not blindly change the radar `.cfg` for this patch**; adjust/test radar settings in a separate experiment.
