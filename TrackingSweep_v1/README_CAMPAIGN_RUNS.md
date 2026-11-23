# Case/Run Campaign Sweep Launcher

Use this alongside `TrackingSweep_v1/sweep_tracking_v13.py` **inside the existing HooLetTheDogsOut repository**. The runner replays the actual installed v13 tracker; it does not modify live code.

## Folder naming

Your recording folders are recognized by a case/run prefix, such as:

```
campaign_data/C01R01_10252026/points.csv
campaign_data/C01R02_10252026/points.csv
campaign_data/C01R02_10252026_FAILED01/points.csv
campaign_data/C01R02_10252026_REDO01/points.csv
campaign_data/C18R03_11022026/points.csv
```

- `C01` = case 1, `R02` = run 2; the date is ignored for matching.
- Failed folders are excluded automatically.
- `--variant auto` chooses a redo over the original of the same case/run if a redo is available. `--variant original` selects original-only; `--variant redo` selects redo-only.
- If multiple valid dates/revisions exist, the newest date / redo revision is chosen and **printed**.
- Requires `points.csv` in each trial folder and `imu.csv` for moving-radar compensation. `frames.csv` is recommended.
- Each run R01, R02, ... is swept separately to avoid treating different people/scenes as a continuous track; the result files are then aggregated by configuration.
- Only runs with at least two selected cases are processed. Missing case/run folders are reported and skipped.

## Install

Extract `HooLetTheDogsOut_CampaignSweep_v1_1.zip` to `C:\capstone\HooLetTheDogsOut`, preserving `TrackingSweep_v1/`.
The existing `sweep_tracking_v13.py` is included, plus `sweep_campaign_runs.py` and two example grids.

PowerShell commands, from repository root:

```powershell
cd C:\capstone\HooLetTheDogsOut

# Check the discovery, without processing radar data.
.\.venv\Scripts\python.exe .\TrackingSweep_v1\sweep_campaign_runs.py `
  --data-root .\campaign_data --cases 1,2,17,18 --runs all --list-only

# Fast smoke test: one run of one negative and one positive case.
.\.venv\Scripts\python.exe .\TrackingSweep_v1\sweep_campaign_runs.py `
  --data-root .\campaign_data --cases 1,2 --runs 1 `
  --preset small --max-frames 150 --out .\sweep_quick

# Main sweep across selected cases and all available runs.
.\.venv\Scripts\python.exe .\TrackingSweep_v1\sweep_campaign_runs.py `
  --data-root .\campaign_data --cases 1,2,17,18 --runs all `
  --grid-file .\TrackingSweep_v1\grids\continuity_plus.json `
  --out .\sweep_continuity --write-traces

# Separate motion-sensitivity sweep; do not combine grids at first.
.\.venv\Scripts\python.exe .\TrackingSweep_v1\sweep_campaign_runs.py `
  --data-root .\campaign_data --cases 1,2,17,18 --runs all `
  --grid-file .\TrackingSweep_v1\grids\motion_plus.json `
  --out .\sweep_motion
```

`--runs 1,2,3` runs just those repetition indices. `--runs all` uses every discovered run for selected cases. `--variant original` prevents auto-preference for redos.

**Default mode is `cached-lag`;** `stationary-reference` is valid only with genuinely stationary radar cases, e.g. 1,2,9,10,33,34, and is rejected for selected moving-radar cases.

## Grid sizes

`continuity_plus.json`: 3 × 2 × 2 × 2 × 2 = 48 combinations **plus baseline** (49).

`motion_plus.json`: 3 × 2 × 2 × 2 = 24 combinations **plus baseline** (25).

Each configuration is run against every selected recording. The expensive compensation is cached once per recording **per output directory**. For full-length 60-case sweeps, start small and allow sufficient runtime and disk space.

## Outputs

```
sweep_continuity/
    selected_recordings.csv                # Exact folders, including any redos chosen
    ranked_configs_all_runs.csv            # Aggregated proxy rankings
    per_trial_metrics_all_runs.csv         # One row per configuration/case/run
    R01/ranked_configs.csv
    R01/per_trial_metrics.csv
    R01/cache/...                          # Cached compensation for R01 files
    R01/traces/...                         # Only when --write-traces
    R02/...
```

### Limitations

- This is **not** validated dog/person detection accuracy without ground-truth movement intervals and spatial target annotations.
- Frames with a stationary person can still produce confirmed *spatial* tracks, but moving alerts should be false.
- The 3.5 m minimum range excludes your 2 m scenarios by design, so do not include them when assessing positive alert coverage.
- The merged heuristic score weights each included recording, so uneven numbers of repeats across cases can bias rankings. Review per-case/per-run rows before selecting a configuration.
- Offline replay cannot validate real Pi runtime or the 300 ms alert latency.
- The helper does not pass `--labels` because labels usually require run-specific movement timing. Use the base script with a run-specific manifest and labels for scored/annotated experiments.
- If your recordings use different column headers than described in the base README, adapt the reader rather than silently interpreting wrong data.
