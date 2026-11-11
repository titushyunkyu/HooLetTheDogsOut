# HooLetTheDogsOut — resumable radar + BNO085 test campaign

This runner **does not replace** your working `pi_radar_imu_pov.py` (or `pi_radar_imu_live.py`). It launches the existing program once per test, with **Config 04** and `--imu` enabled for **every** trial, including stationary trials. It automatically stores a manifest, logs, trial metadata, and per-attempt sensor data. It skips completed trials when restarted.

## Important planning correction

The Room and Field descriptions enumerate **nine** distinct motion/target scenarios, although the proposed multipliers say eight. At three repetitions:

| Environment | Scenarios per physical setup | Configurations of setup | Trials |
|---|---:|---:|---:|
| Room — Rice basement classroom | 9 | 2 radar modes × 2 obstacle conditions | 108 |
| Field — O'Hill Field | 9 | 2 radar modes | 54 |
| Near building — E-Way building | 3 | 2 radar modes | 18 |
| Near trees — O'Hill Field | 3 | 2 radar modes | 18 |
| **Total** | | | **198** |

To generate exactly 180, intentionally omit one of the nine **Room and Field** scenarios with `--omit-general <scenario_slug>` (e.g. `--omit-general two_side_to_side_8m`); no case is omitted by default. Your team should decide, rather than silently excluding a test.

**Recommended additional controls:** `--include-controls` adds an empty-scene recording (no intended person) for each environment/obstacle/radar-mode combination, repeated three times. This adds **30** runs (198 → 228). These controls are especially valuable for your eventual environmental-clutter classifier. `clear` means **no occluding obstacles**, not an empty scene.

## Prerequisites

- Raspberry Pi 5 (or equivalent machine running your **working** combined radar + BNO085 program) with the environment-specific I²C/GPIO configuration already working.
- Working Config 04 `.cfg` in your repository.
- One of your existing combined apps, e.g. `pi_radar_imu_pov.py`, accepting `--cli`, `--data`, `--cfg`, `--out`, `--duration`, `--imu`, `--imu-hz`.
- Verified radar CLI and data port paths (`python -m serial.tools.list_ports -v`). Stop any other serial port user/dashboard process before recording.
- BNO085 **rigidly attached to the same assembly as the radar** during moving-radar tests; otherwise its motion readings cannot correct radar motion.
- Enough disk space; raw packet logging across hundreds of trials can grow large.

This runner uses only Python standard-library modules; install the hardware dependencies of your existing combined app in the Pi virtual environment.

## Set up (once for the campaign)

Copy `study_campaign.py` into the existing repository. From its root:

```bash
cd ~/HooLetTheDogsOut
./.venv/bin/python study_campaign.py init --root campaign_data --repeats 3 --duration 30
```

If desired, add `--include-controls` **when initializing**. A test plan is deliberately not overwritten once created.

Review your test IDs and cases:

```bash
./.venv/bin/python study_campaign.py status --root campaign_data --show-remaining
```

Also review `campaign_data/test_manifest.csv` (can open in Excel/Sheets). It automatically updates after each trial.

## Run all incomplete tests (one command, with supervised per-trial prompts)

```bash
./.venv/bin/python study_campaign.py run \
  --root campaign_data \
  --app pi_radar_imu_pov.py \
  --cli /dev/ttyUSB0 \
  --data /dev/ttyUSB1 \
  --cfg configs/04_AOP_range40_tx3dB_cfar4p5.cfg \
  --imu-hz 10
```

**Replace ports and config path** with the ones that already work in your current live dashboard. Prefer persistent `/dev/serial/by-id/...` serial device paths if correctly identified. Use `--app pi_radar_imu_live.py` if that is your working combined app.

For **every** trial: set up the scene, verify people/obstacles and marked distances, press the board reset button, then press Enter. The next prompt appears after the previous recording finishes. Press `S` to skip the current case *temporarily* or `Q` to quit. Press `Ctrl+C` to abort a currently active recording. The partial data is retained.

The runner saves radar `points.csv`, `frames.csv`, `frames.bin` and IMU `imu.csv` even when the radar is stationary. **Do not disable IMU** for stationary trials: they form the baseline needed to quantify gyro/orientation bias and timing.

### Recommended one-trial smoke test

Before attempting the full dataset, run one case and verify both sensors:

```bash
./.venv/bin/python study_campaign.py run --root campaign_data \
  --app pi_radar_imu_pov.py --cli /dev/ttyUSB0 --data /dev/ttyUSB1 \
  --cfg configs/04_AOP_range40_tx3dB_cfar4p5.cfg --imu-hz 10 --max-trials 1
```

Inspect `frames.csv`, `points.csv`, `imu.csv`, `frames.bin`, `console.log`, and `attempt_status.json` in the generated attempt folder. If an IMU error appears or one stream is absent, the trial is **not** marked complete.

### Resume after a computer restart, a USB disconnect, or power loss

Use the exact same `run` command. Completed trials are skipped. Unfinished/failed cases receive **new** `attempt_002`, `attempt_003` etc. directories; earlier attempts are never overwritten.

To start at a specific stable trial ID:

```bash
./.venv/bin/python study_campaign.py run --root campaign_data \
  --app pi_radar_imu_pov.py --cli /dev/ttyUSB0 --data /dev/ttyUSB1 \
  --cfg configs/04_AOP_range40_tx3dB_cfar4p5.cfg \
  --from-id RM-CLR-FIX-SP-R01
```

To collect only one environment (useful when moving between sites):

```bash
./.venv/bin/python study_campaign.py run --root campaign_data \
  --app pi_radar_imu_pov.py --cli /dev/ttyUSB0 --data /dev/ttyUSB1 \
  --cfg configs/04_AOP_range40_tx3dB_cfar4p5.cfg --only-env field
```

Other filters: `--only-env room|field|building|trees`, `--only-mode stationary_radar|moving_radar`, `--only-scenario person_side_to_side_8m`, `--max-trials 5`, and `--dry-run` (no hardware use). `--auto-next` suppresses operator prompts; **do not use** it when scenes need human setup or radar resets.

### Move recording responsibilities to another Pi

1. Stop recording on the old Pi. Copy the **entire `campaign_data/` folder**, not just `test_manifest.csv`, to the new machine (an external SSD, `rsync`, or an archive are fine).
2. Clone/pull your code repository on the new Pi; create a **new local virtual environment** and install dependencies. Do not copy the old `.venv`.
3. Connect radar and BNO085 to the new Pi, enable I²C, and verify both work.
4. Copy `campaign_data/` under the same project root and run `status`.
5. Run the same campaign using the new Pi's correct `--cli` and `--data` port paths. The `--app` and `--cfg` arguments may also differ by path.

**Do not run two machines writing to the same campaign folder at once.** The runner supports moving the campaign, not simultaneous distributed recording. Python IMU GPIO/I²C code designed for Pi does not become usable on an ordinary Windows PC just by copying CSVs.

### Stored folder layout

```text
campaign_data/
  plan.json                    # immutable catalog of all trials
  test_manifest.csv            # live index and status for each trial
  trials/
    room/
      clear/
        stationary_radar/
          stationary_person/
            repeat_01/
              attempt_001/
                points.csv
                frames.csv
                frames.bin
                imu.csv
                config_used.cfg
                expected_cfg.cfg
                metadata.json
                capture_info.json
                console.log
                attempt_status.json
              attempt_002/    # only if the first attempt was incomplete
              trial_status.json
```

A successful `trial_status.json` records the selected accepted attempt. If power fails while a trial is running, the attempt retains its original data, and the next launch creates a new attempt. Its prior state will be marked interrupted. Each `capture_info.json` records the machine name, code and configuration checksums, requested IMU rate, operator notes and setup information.

### Automatic validation

A trial is automatically marked complete only if the process returns successfully, required files exist, the radar and IMU CSV headers are present, and minimum sample counts are met. The default minimum is **50%** of expected radar frames (~18.2 frames/s with 55 ms Config 04) and requested IMU samples; lower-than-80% coverage produces a warning. These are **sanity checks**, not proof of synchronized acquisition, complete recording, low false-alarm rate or target detection. Review warnings and repeat suspect trials manually.

The runner has a hard overall timeout and a no-output watchdog to recover from a hung acquisition process. If the radar disconnects, stop and reset it, check USB/serial ports, then rerun: the previous attempt stays on disk. With unexpected power loss, data not yet flushed by the combined application might be incomplete. Back up between sites.

### Experimental controls / labeling guidance

- Measure distances from the **radar**, not from the Raspberry Pi case; record actual left/right positions and heights where possible.
- Keep radar **height, antenna pointing direction, the Config 04 file, and movement protocol** consistent between matched tests.
- Write operator notes when prompted: wind, foliage motion, obstacles, whether there was a wall/glass, walking speed, IMU/radar mount, approximate person positions, and anything unexpected.
- For moving radar, log whether motion was mostly rotation, walking translation, or both; repeat comparable motion patterns. The IMU is not automatically removing ego-motion in the current app.
- Record a separate ground-truth video or event log if possible. A scene-level label such as `two_people_moving` does **not** assign ground-truth identities to each point or guarantee a person was visible throughout the trial.
- Prefer 10 Hz IMU initially if that is stable with your BNO085. Increase to 25 Hz only if full-session data collection is reliable; fast rotation benefits from a higher rate.
- Keep using Config 04 across all trials. If hardware/software configuration changes, start a **new named campaign** or log the change explicitly; avoid mixing inconsistent conditions in the same dataset.

### Git and backups

Add `campaign_data/` to `.gitignore` (the dataset is too large for normal Git). Store the code, plan structure and README in Git; use external disk/cloud with versioned backups for raw data. Don't change the shared plan file once collection begins.
