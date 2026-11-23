# v13 Offline Tracking Parameter Sweep

Runs the **actual installed `object_tracker.py` and `alert_logic.py`** on your recorded trials. Recomputes your `cached-lag` compensation once per recording using `offline_window_compensation.py` / your teammate's `test_compensate/compensate.py`, caches the results, and then replays multiple tracker parameter sets against those exact same compensated frames. The tracker is reset at the start of every (trial, configuration) run. No changes to your live radar code, thresholds, Git branches, or firmware are made.

**Important:** This is an offline **replay/diagnostic optimizer**, not verified target-classification accuracy or a measurement of physical vibration latency. If you don't annotate which tracks are the person(s), a wall track could inflate the apparent detection coverage. Avoid claiming that the highest heuristic score is the best dog detector.

## 1. Install on your Windows development machine

Extract the ZIP into `C:\capstone\HooLetTheDogsOut`. You should have this layout:

```
HooLetTheDogsOut/
  object_tracker.py
  alert_logic.py
  postcomp_filter.py
  offline_window_compensation.py
  test_compensate/compensate.py
  TrackingSweep_v1/sweep_tracking_v13.py
  campaign_data/.../points.csv
```

Use your existing `.venv` and installed dependencies (`numpy`, `scipy`, `pandas`). **Do not copy over or replace any of the project runtime files.** Keep your working v13 configuration.

## 2. Start small: one negative and one positive test

In PowerShell:

```powershell
cd C:\capstone\HooLetTheDogsOut
.\.venv\Scripts\python.exe .\TrackingSweep_v1\sweep_tracking_v13.py `
  --data-root .\campaign_data `
  --trials 1,2,17,18 `
  --preset small `
  --max-frames 150 `
  --out .\sweep_results_quick
```

Trial 1 and 17 contain **stationary people** (should not cause *independent-motion* alerts), while 2 and 18 contain people moving toward/away. This balances positive and negative alert scenarios. It is a *trial-level approximation*: any standing/walking transitions within a trial should be annotated for valid scoring.

If that works, rerun without `--max-frames` and with the 17-configuration `continuity` grid:

```powershell
.\.venv\Scripts\python.exe .\TrackingSweep_v1\sweep_tracking_v13.py `
  --data-root .\campaign_data `
  --trials 1,2,17,18,33,34,41,42 `
  --preset continuity `
  --out .\sweep_results_full `
  --write-traces
```

**Recommendation:** Begin with 2–4 trials before running a full sweep. Separate indoor and outdoor recordings in the results to check robustness instead of overfitting one scene.

## 3. What should your recorded trial directory contain?

Each trial is a directory with these filenames:

- `points.csv`: `frame_num,point_index,host_monotonic_ns,x_m,y_m,z_m,doppler_m_s,snr_ti_units` (other columns allowed)
- `imu.csv`: `host_monotonic_ns,quat_i,quat_j,quat_k,quat_real,gyro_x_rad_s,gyro_y_rad_s,gyro_z_rad_s,accel_x_m_s2,accel_y_m_s2,accel_z_m_s2`
- `frames.csv`: `frame_num,host_monotonic_ns` (recommended; retains frames containing zero radar points)

The program automatically searches for folder names like `test_02`, `trial_02`, `case_02`, including nested folders. If your recordings have different names, make a `trial_map.csv` (example included):

```csv
trial_id,path
1,campaign_data/recording_for_case_01
2,campaign_data/recording_for_case_02
17,campaign_data/recording_for_case_17
18,campaign_data/recording_for_case_18
```

`path` is relative to the **directory containing `trial_map.csv`**. Then supply:

```powershell
  --map .\trial_map.csv
```

If your old campaign was only saved as `frames.bin`, convert it to your existing `points.csv` format first. The script does not silently interpret raw binary or assume a packet format.

## 4. Make your own sweep grid

Create `my_grid.json`:

```json
{
  "gate_m": [0.8, 1.0, 1.2],
  "reacquire_max_gap_s": [0.30, 0.45, 0.60],
  "lost_timeout_s": [0.8, 1.0],
  "support_window_s": [0.48, 0.65]
}
```

This gives 3 × 3 × 2 × 2 = **36 combinations**, plus a baseline. Use `--grid-file .\my_grid.json`. By default the runner allows at most 120 configurations (change with `--max-combinations`). The baseline uses the actual `TrackerSettings.compensated_movers()` values in your current installed `object_tracker.py`; the sweep changes only explicitly specified keys. For example, an easier first pass is 2 × 2 × 2 × 2 = 16 plus baseline.

You can also test Doppler thresholds as a *downstream replay selection* without recomputing the ego estimate:

```json
{
  "mover_threshold_m_s": [0.25, 0.35, 0.45],
  "gate_m": [0.8, 1.0],
  "reacquire_max_gap_s": [0.30, 0.45]
}
```

For broad compensation algorithm changes (different lookahead, different IMU fusion, etc.), rerun a separate compensation cache with different options; these are **not** just tracker settings.

## 5. Labels and score limitations

The user-provided trial descriptions are used to establish **rough expectations**:

- Moving-person cases: positive independent-motion trials (e.g. 2, 18, 34, 42)
- Stationary-person cases: negative independent-motion trials (e.g. 1, 17, 33, 41)
- Building/tree occlusion cases 49–60: unscored by default (line of sight changes)
- At a 3.5 m minimum range, **2 m lateral cases** 3, 11, 35, 43 are unscored by default; they are intentionally excluded from the alert zone
- Cases 19 and 27 were omitted in the provided case list and aren't accepted

If you know when the person was actually moving, create a CSV:

```csv
trial_id,start_s,end_s,expected_moving,x_m,y_m,radius_m
2,0.0,3.0,0,,,
2,3.0,12.0,1,,,
2,12.0,16.0,0,,,
1,0.0,25.0,0,,,
```

Supply `--labels .\labels.csv`. Times are seconds since the **recording's first radar frame**, not the beginning of the delayed-compensation output. Rows not covered by a label are **unscored for that trial**. Optionally give a local-coordinate target circle (`x_m,y_m,radius_m`) to reject spatially unrelated wall tracks from being counted as successful person detections. Such spatial labels are meaningful only when they use the same **radar-local** frame as the replayed track outputs, and must be updated if the radar moves substantially.

Without spatial labels, the result's `confirmed_coverage` is **any confirmed object**, and will count false positive wall tracks as coverage. Treat it as a debugging proxy, not recall. Inspect frame-level traces and separately review the strongest and weakest settings. Stationary-person trials may legitimately contain confirmed *stationary* objects, but should **not** produce moving alerts.

## 6. Outputs

- `sweep_results*/cache/`: compensated-point caches (created **once per recording**, reused while inputs and compensation settings are unchanged)
- `ranked_configs.csv`: all configurations, sorted by a transparent **heuristic proxy score** only when you have both positive and negative tests
- `per_trial_metrics.csv`: per-configuration, per-trial detection coverage, moving coverage, alert counts, track IDs, blink rate, quality and more
- `run_info.json`: inputs, settings and full results for reproducibility
- `traces/*.csv`: frame-by-frame track availability and Hungarian pooled/recovery match counts if `--write-traces` is enabled

**Note:** `capture_to_process_s=0` in offline alert replay intentionally bypasses the real-time wall-clock lag check. All offline alert results are algorithmic; **this program cannot establish the 300 ms requirement**. Perform a separate physical Pi latency experiment with timestamps.

## 7. Comparing stationary-reference and cached-lag

For a **stationary-radar-only** trial, you can use:

```powershell
.\.venv\Scripts\python.exe .\TrackingSweep_v1\sweep_tracking_v13.py `
  --data-root .\campaign_data --trials 1,2 `
  --mode stationary-reference --preset small --out .\sweep_stationary
```

This sets ego velocity to zero; it is **explicitly forbidden** for the moving-radar cases. Use the default `--mode cached-lag` and recorded IMU for moving-radar cases. `--mode offline-window` is available for closer offline algorithm comparison, but is computationally expensive.

## 8. Practical experimental procedure

1. Use a first group of 2–4 trials to find a few plausible configurations.
2. Score at least one stationary negative test and one moving positive test, preferably for both indoor and outdoor scenes.
3. Label time intervals (and if possible approximate target position regions) for the finalists.
4. Validate the top 2–3 on **held-out trials not used to choose settings**.
5. Test those configurations on the Raspberry Pi and measure alert latency separately.

The tool does **not** adapt parameters online. That is intentional: a repeatable offline sweep is easier to measure, compare, and defend in your capstone report.
