# HooLetTheDogsOut — Live Alert & Tracking Debug Dashboard (v3)

This release upgrades the **v2 alert-ready add-on**. It does **not** connect GPIO or drive the haptic hardware, and it does not replace `pi_radar_imu_live.py` or modify `config04_AOP_8m.cfg`/TI firmware.

## Why this version

The v2 dashboard displayed a textual alert status and an experimental track plot at the end of a long page. It was difficult to see whether a particular radar point was associated with the track that caused the alert. More importantly, the object tracker intentionally cleared tracks each time ego-motion quality changed between trusted and untrusted; when quality fluctuates frequently (like in your old recording), confirmed track markers can be rare. The absence of a visible marker does not necessarily mean the radar was not receiving points.

**v3 improvements:**

- Large live **ALERT ON / ALERT OFF** status at the **top** of the page, with state (`ALERT`, `CLEAR`, `UNVERIFIED`, `OBJECT_ONLY`, `STALE`, etc.), reason, and alerting track ID.
- A synchronized top-down debug chart showing the **same-frame raw radar returns** as well as colored instant clusters, track-associated points, and the **red ring around the ID responsible for the current alert**.
- Retains the last alert's **track ID and position** so short alerts can be investigated after the ON event; the historic ring is dashed and disappears after about six seconds. It is **not** a current object claim.
- Every track lists its status, distance, number of current highlighted radar points, matching history, and estimated speed.
- Shows raw single-frame clusters **even when ego-motion compensation fails**, which makes it possible to see whether the fault is clustering, multi-frame association, or motion verification. **These raw clusters never directly trigger the alert.**
- Displays a track-reset count and troubleshooting note when ego-motion confidence changes, helping explain why tracking appears empty.
- Adds `current_point_indices` as the last column of `object_tracks.csv` (semicolon-separated indices into the same frame's `points.csv`); the dashboard uses this same mapping.
- Requires at least **two points in the current frame** to form a multi-frame candidate. This avoids treating a persistent isolated singleton as a confirmed object solely because points accumulated across historical frames. This is a more conservative starting threshold and should be validated with small/weak targets.
- Keeps the existing fail-closed live binary alert policy, `alert_events.csv`, `alert_decisions.csv`, existing IMU logger, and `--no-dashboard` headless option.

## Install on the Raspberry Pi

Transfer `HooLetTheDogsOut_AlertDashboard_v3.zip` into your existing project directory, then from that directory:

```bash
cd ~/HooLetTheDogsOut
unzip HooLetTheDogsOut_AlertDashboard_v3.zip

# Replace ONLY the experimental add-on files. Does not touch your original pi_radar_imu_live.py.
cp alert_debug_v3/{pi_radar_imu_tracking.py,object_tracker.py,alert_logic.py,ti_target_decode.py,tracking_live_doppler.py,tracking_panel.py,replay_object_tracking.py,requirements-tracking.txt} .

./.venv/bin/python -m pip install -r requirements-tracking.txt
./.venv/bin/python -m unittest discover -s alert_debug_v3/tests -v
```

Do not run the old and new radar programs simultaneously. Exit the old process with Ctrl+C so it releases both USB serial ports and port 5000.

## Run LIVE with the dashboard

```bash
./.venv/bin/python pi_radar_imu_tracking.py \
  --cli /dev/ttyUSB0 \
  --data /dev/ttyUSB1 \
  --cfg ./config04_AOP_8m.cfg \
  --out sessions/alert_dashboard_v3_01 \
  --duration 0 \
  --imu --imu-hz 25
```

Open `http://<PI-IP>:5000` on a browser on the same network (or `http://127.0.0.1:5000` on the Pi). Hard-refresh once after upgrading if your browser was open on the previous version. Each `--out` directory must be **new**.

The new diagnostics appear at the top of the page; all the original raw plots, ego-compensated Doppler plots, and IMU status remain below. The tracker runs regardless of whether a browser is open.

For headless operation, add `--no-dashboard` and use a different, new `--out` folder.

## How to interpret the new display

| Dashboard item | Meaning |
| --- | --- |
| **ALERT ON** | A verified independently-moving object met the existing alert policy. It would request a haptic pulse once that hardware interface is implemented. |
| **ALERT OFF — CLEAR** | No supported verified moving target currently warrants an alert. Not a guarantee that the area is safe. |
| **ALERT OFF — OBJECT_ONLY** | At least one persistent object cluster exists, but no reliable moving-object alert is justified. |
| **ALERT OFF — UNVERIFIED** | IMU/ego-motion or processing quality is insufficient; the detector suppresses vibration requests. |
| **ALERT OFF — STALE** | Radar processing has stalled and the watchdog has cleared the output. |
| Gray raw points | Point-cloud returns (unclassified). |
| Yellow raw clusters | Clusters from only the current frame; useful visual evidence but **not** verified objects. |
| Blue/cyan/orange tracked points | Tentative, confirmed, or moving track assignment. |
| Red ring and red points | Track IDs and points associated with the active alert on that frame. |
| Dashed 'last #ID' marker | Previously triggered alert location for debugging, **not** a current detection. |

**Important:** Object tracking does not identify a dog; all moving-object labels are provisional. The TI tracking output is still logged separately for comparison. The dashboard is intended only for debugging.

### If you see points but no tracked objects

1. Read the raw-cluster count: if zero, the points may be too sparse or isolated for DBSCAN.
2. If yellow raw clusters exist but no blue/cyan tracks, check whether enough consecutive frames matched, and whether the `track_reset_count` is increasing.
3. Check `Ego: radar/held/none` and the `UNVERIFIED` alert state. The original live estimator often reports `held` or `none`; it needs further validation on the moving leash.
4. Check `object_tracks.csv`, `live_ego.csv`, `alert_decisions.csv`, `alert_events.csv` from the newest session. `current_point_indices` maps current-track points back to that frame's raw point indices.
5. To test sensor detections in a **genuinely stationary** setup, `--assume-stationary` is available, but **never** use it for walking/leash-motion trials. It changes the physical assumption; do not confuse its results with real ego-motion compensation.

## Validation completed (no physical Pi available here)

- 25 synthetic/replay-focused unit tests pass, including same-frame index matching and the retention of the previous alerting track identity.
- A browser smoke test displayed **ALERT ON**, highlighted the correct points and track ID, and reported no JavaScript errors.
- The full original `doppler_test06` session replay processed **11,774 frames**. There was **one alert ON event** with the updated thresholds. The original recording is not ground-truth labeled, so this does not establish accuracy or false-positive rate.
- Physical Raspberry Pi + TI radar + BNO085 operation, target recall, false-alert rate, and end-to-end latency remain **unverified**. Motor actuation will require a separate hardware-specific module.
