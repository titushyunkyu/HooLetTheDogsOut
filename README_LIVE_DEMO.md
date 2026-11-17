# HooLetTheDogsOut — v8 live-only, before/after tracking

This package contains **seven current tracking files**, PowerShell installer and cleanup scripts, tests, and this guide. It **does not replace** `live_doppler.py`, `test_compensate/compensate.py`, the TI point parser, or your radar firmware.

## What's new

- **Live-only mode is the default.** The program runs continuously in RAM. It writes **no** `frames.bin`, `frames.csv`, `points.csv`, `imu.csv`, `live_ego.csv`, `points_compensated_live.csv`, `object_tracks.csv`, or alert CSV, and it does **not** create a `sessions/` folder. It still collects IMU data, runs compensation, clusters targets, tracks objects, generates the binary alert, and serves the live dashboard.
- **Opt-in data capture** is available with `--record --out sessions/my_test` only when you explicitly need diagnostic logs again. Existing old sessions are not deleted by the application; the cleanup script can delete them explicitly.
- **A single before/after dashboard** replaces the old duplicate XY/YZ/compensation/diagnostics graphs. **Before:** every raw radar point, in the same processed frame. **After:** only the current-frame points belonging to **confirmed and fresh** tracked objects, after the causal compensation, `is_mover` filter, DBSCAN, Hungarian assignment, and Kalman filter. Unconfirmed candidates, background points, loose clusters, and coasting predictions do not appear in the after graph. A blank after graph means there is no qualifying confirmed object in that frame.
- **10 m forward view**, **-5 m to +5 m lateral view**, dashed **8 m warning boundary** in both charts. The custom tracker can keep confirmed tracks out to **10 m**, but the **alert policy still requires <=8 m**. The `config04_AOP_8m.cfg` radar configuration has range/tracking limits near 8 m, so its returns may not reach the 8–10 m preview region. Widening a plot and software filter **does not** increase radar hardware/detection range; a separately validated radar configuration is needed for meaningful >8 m sensing.
- **No new algorithm for ego-motion estimation.** The existing teammate-authored **causal** `live_doppler.LiveDoppler.process()` is reused unchanged. In RAM-only mode, the new tracking subclass runs its same `process()` method without calling the base class's CSV-writing loop. It does not produce the exact future-smoothed offline `compensate.py` results.

## Install from Windows (PowerShell, in repository root)

1. Extract the downloaded ZIP inside your `HooLetTheDogsOut` working directory. It creates exactly one `live_demo_v8/` folder.
2. Ensure you are on `live-tracker` and you still have `helloworld.txt` and the existing dependency files:

```powershell
git branch --show-current
.\live_demo_v8\install_live_demo_v8.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements-tracking.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

If PowerShell blocks a local script due to execution policy, run it as `powershell -ExecutionPolicy Bypass -File .\live_demo_v8\install_live_demo_v8.ps1` in a standard PowerShell terminal. Do not modify machine-wide policies.

3. The install copies seven `.py` files into the repository root, tests into `tests/`, a cleanup script into `scripts/`, and this guide to `README_LIVE_DEMO.md`. The installer **never deletes** your original acquisition/compensation modules or `helloworld.txt`.
4. On the Pi (after transfer or `git pull`), with the original dependencies already installed:

```bash
cd ~/HooLetTheDogsOut
./.venv/bin/python -m pip install -r requirements-tracking.txt
./.venv/bin/python pi_radar_imu_tracking.py \
  --cli /dev/ttyUSB0 --data /dev/ttyUSB1 \
  --cfg ./config04_AOP_8m.cfg \
  --duration 0 --imu --imu-hz 25
```

Open `http://<PI-IP>:5000`. **No `--out` or `--record` is needed.** You may keep using `--strict-tracking` if your lab test calls for it, or `--mover-threshold 0.65` to experiment with tighter post-compensated motion filtering. Do not use `--assume-stationary` while walking the leash.

To opt IN to recording for a validation experiment:

```bash
./.venv/bin/python pi_radar_imu_tracking.py \
  --cli /dev/ttyUSB0 --data /dev/ttyUSB1 \
  --cfg ./config04_AOP_8m.cfg \
  --duration 0 --imu --imu-hz 25 \
  --record --out sessions/validation_01
```

**Recording is OFF unless `--record` is specified**. An old command that includes `--out` without `--record` shows a warning and records nothing.

## Clean old files (Windows PowerShell, repository root)

The optional script defaults to a **preview** without deleting:

```powershell
.\scripts\cleanup_live_tracker.ps1
```

After verifying v8 runs and you want old versions permanently deleted:

```powershell
.\scripts\cleanup_live_tracker.ps1 -Apply -RemoveSessions
```

This will delete earlier `alert_*`, older tracker-version folders, old experiment scripts, `compensated_tracking_v7/`, old `configs/`, and existing **`sessions/` including any prior captures**. Use `-RemoveCampaignData` only if you also intend to delete the old `campaign_data/`. It preserves `helloworld.txt`, current tracking modules, your teammate's compensation and original radar/IMU dependencies. Deleted local untracked data cannot be recovered by switching Git branches.

For a minimal repository after running the installer and cleanup, remove this extracted installation folder **after** you have finished using the scripts:

```powershell
Remove-Item .\live_demo_v8 -Recurse -Force
```

A useful `.gitignore` includes:

```gitignore
.venv/
__pycache__/
*.pyc
sessions/
campaign_data/
.vscode/
```

`.gitignore` only affects **untracked** files. Previously committed files under `sessions/` stay tracked until you explicitly untrack/remove them in your branch. Check `git status --short` and `git diff --stat` before committing.

## Runtime code layout

```text
HooLetTheDogsOut/
  pi_radar_imu_tracking.py    # UART acquisition, IMU worker, HTTP server
  tracking_live_doppler.py    # compensation -> is_mover -> tracking -> alert
  postcomp_filter.py         # post-compensation mover point/index filter
  object_tracker.py          # DBSCAN + assignment + Kalman
  alert_logic.py             # binary warning state machine (max 8m)
  tracking_panel.py          # only two before/after plots (max 10m)
  ti_target_decode.py        # optional TI firmware track comparison
  live_doppler.py            # teammate's unchanged causal compensation
  test_compensate/           # teammate's original offline code
  dog_radar_point_logger_v2.py
  radar_live_dashboard.py    # reused SharedState only
  config04_AOP_8m.cfg
  tests/
  scripts/cleanup_live_tracker.ps1
  README_LIVE_DEMO.md
  requirements-tracking.txt
  helloworld.txt             # protected
```

## Verification scope

The package runs the prior clustering/alert regression tests and new checks for before/after filtering, 10m display limits, and RAM-only operation. **Physical Pi + radar + IMU integration is not verified in this environment.** No dog classifier, guaranteed 10m sensor detection, validated 300ms physical vibration, or haptic motor output is claimed. The display can be cleaner than the true detector is accurate; validate with labeled targets.
