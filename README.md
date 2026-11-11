# AWR6843AOPEVM: Config 01 vs 04 A/B test

Copy `run_ab_tests.ps1` and `compare_ab_tests.py` to your `C:\capstone\HooLetTheDogsOut` repository folder. Keep the existing files:

- `.venv\Scripts\python.exe` (your local virtual environment)
- `dog_radar_point_logger_v2.py`
- `configs\01_AOP_range40.cfg`
- `configs\04_AOP_range40_tx3dB_cfar4p5.cfg`

## Recording

Close TI Visualizer/UniFlash. Plug radar into COM4 (Enhanced CLI) and COM5 (Standard Data), or specify your ports. Set up 7 m and 8 m marks **from the radar**, in a long room with as little reflective clutter as practical.

Run in PowerShell in the repository:

```powershell
.\run_ab_tests.ps1 -CliPort COM4 -DataPort COM5 -Repetitions 2 -DurationSeconds 30
```

If script execution is blocked:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_ab_tests.ps1
```

For a quick initial target-only A/B comparison:

```powershell
.\run_ab_tests.ps1 -Scenarios people_7to8m -Repetitions 1
```

For a larger test, use three repeats. The script alternates order 01→04, then 04→01, to minimize sequence effects. Before **every trial**, press board reset and ENTER. The script saves a full logger session and a `trial_info.json` in a uniquely named directory under `sessions\ab_tests`. It also writes a `.log` in that directory's parent.

Three conditions:

1. `empty` — stationary radar, no moving people/animals.
2. `people_7to8m` — stationary radar, two people walk between approximately 7 m and 8 m; same paths/speed for both configs.
3. `moving_radar_empty` — no moving people, gently hand-translate/rotate a **securely mounted** radar toward static background to mimic leash motion. Keep equipment and USB cable secure. This shows **false motion due to ego-motion**, but will not measure IMU compensation yet.

Optional: add a fourth test later with `people_7to8m` and radar hand motion together once IMU logging is working. Do not confuse moving-radar detections with genuine object velocity.

## Analyze

```powershell
.\.venv\Scripts\python.exe .\compare_ab_tests.py --root .\sessions\ab_tests
```

The comparison uses every valid frame including empty ones, checks target range 6.5–8.5 m and +/-50 degree boresight angle, and reports the percentage of frames with candidate points and Doppler magnitude >=0.3 m/s. It creates `ab_per_trial.csv` and `ab_summary.csv` in `sessions\ab_tests`. Try different thresholds, e.g. `--min-doppler 0.15` or `--azimuth-deg 65` if appropriate to actual test geometry.

**These are not detection accuracy percentages.** Range-only and motion proxies can be caused by walls, multipath or movement of the radar itself. A full detector will need spatiotemporal grouping, labels, and synchronized IMU signals.

## Moving-leash recommendation

Keep configuration 01 as conservative default until moving-radar controls show whether 04 provides more useful targets without unacceptable false returns. Both use the same 40 MHz/us chirp (nominal ~10 m unambiguous range); 04 adds TX-power and CFAR sensitivity. Static-clutter filtering and the TI People Tracking firmware assume a stationary/side-mounted device, so a handheld radar + IMU needs its own stabilization and ego-motion compensation on the Pi. Keep fixed mounting/tracker settings for this controlled comparison; do not mistake TI tracker labels as proof of dog detection.
