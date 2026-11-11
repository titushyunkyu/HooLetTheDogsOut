#!/usr/bin/env python3
"""Resumable HooLetTheDogsOut radar+BNO085 data-collection campaign.

Runs the team's EXISTING combined Pi application as a child process.
The script deliberately does not implement radar parsing, IMU reading,
or sensor fusion; those remain in the already-working acquisition app.

Standard library only. Python 3.10+.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import queue
import threading
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 1
ENVIRONMENTS = (
    ("room", "RM", (("clear", "CLR"), ("obstacles", "OBS"))),
    ("field", "FD", (("open", "OPEN"),)),
    ("building", "BL", (("building_edge", "EDGE"),)),
    ("trees", "TR", (("tree_edge", "EDGE"),)),
)
MOTION = (("stationary_radar", "FIX"), ("moving_radar", "MOV"))

# Nine distinct scenarios (not eight) in both room and field.
GENERAL = (
    ("stationary_person", "SP", "One stationary person", "Person stays still at a measured range"),
    ("person_forward_back_8m_center", "FB8", "One person forward/back at 8 m, 0 deg", "Mark 7 and 8 m; walk toward and away from radar along its boresight"),
    ("person_side_to_side_2m", "SS2", "One person side-to-side at 2 m", "Walk laterally at roughly constant 2 m range"),
    ("person_side_to_side_4m", "SS4", "One person side-to-side at 4 m", "Walk laterally at roughly constant 4 m range"),
    ("person_side_to_side_8m", "SS8", "One person side-to-side at 8 m", "Walk laterally at roughly constant 8 m range"),
    ("two_stationary_people", "2SP", "Two stationary people", "Two stationary people at marked, separately recorded positions"),
    ("two_forward_back_8m_pm45deg", "2FB8", "Two people forward/back near 8 m at +/-45 deg", "Each person walks toward/away along the +/-45-degree direction"),
    ("two_side_to_side_4m", "2SS4", "Two people side-to-side at 4 m", "Two people move laterally at roughly 4 m"),
    ("two_side_to_side_8m", "2SS8", "Two people side-to-side at 8 m", "Two people move laterally at roughly 8 m"),
)
BUILDING = (
    ("person_behind_building", "BHD", "Moving person behind building", "Person is occluded by a building; document any line of sight"),
    ("person_round_building_into_view", "BIN", "Person turning building corner into view", "Person comes around a corner into radar view"),
    ("person_round_building_out_of_view", "BOUT", "Person turning building corner away", "Person moves around corner out of radar view"),
)
TREES = (
    ("person_behind_trees", "THD", "Moving person behind trees", "Person moves behind vegetation; record foliage and wind"),
    ("person_round_trees_into_view", "TIN", "Person turning tree edge into view", "Person emerges into view past vegetation"),
    ("person_round_trees_out_of_view", "TOUT", "Person turning tree edge away", "Person moves out of view behind vegetation"),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(value, encoding="utf-8")
    os.replace(temp, path)


def write_json(path: Path, data: dict) -> None:
    atomic_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_trials(repeats: int, duration: int, controls: bool, omit_general: str | None = None) -> list[dict]:
    trials = []
    for env, envcode, conditions in ENVIRONMENTS:
        scenarios = GENERAL if env in ("room", "field") else BUILDING if env == "building" else TREES
        if env in ("room", "field") and omit_general:
            scenarios = tuple(s for s in scenarios if s[0] != omit_general)
        if controls:
            scenarios = (("empty_background", "BG", "Empty background (no people)",
                          "No intended target; document moving leaves, doors, people outside the scene"),) + scenarios
        for occlusion, occode in conditions:
            for scenario, scode, title, procedure in scenarios:
                for mode, modecode in MOTION:
                    for rep in range(1, repeats + 1):
                        ident = f"{envcode}-{occode}-{modecode}-{scode}-R{rep:02d}"
                        trials.append({
                            "id": ident,
                            "environment": env,
                            "obstacle_condition": occlusion,
                            "radar_motion": mode,
                            "scenario": scenario,
                            "title": title,
                            "procedure": procedure,
                            "repeat": rep,
                            "duration_seconds": duration,
                            "relative_dir": (f"trials/{env}/{occlusion}/{mode}/{scenario}/"
                                             f"repeat_{rep:02d}"),
                        })
    assert len({t["id"] for t in trials}) == len(trials)
    return trials


def plan_path(root: Path) -> Path:
    return root / "plan.json"


def load_plan(root: Path) -> dict:
    p = plan_path(root)
    if not p.exists():
        raise SystemExit(f"No plan at {p}. First run: init --root {root}")
    plan = read_json(p)
    if plan.get("schema") != SCHEMA:
        raise SystemExit("Unsupported plan schema; don't overwrite your existing plan.")
    return plan


def trial_dir(root: Path, trial: dict) -> Path:
    return root / trial["relative_dir"]


def attempt_dirs(tdir: Path) -> list[Path]:
    return sorted(p for p in tdir.glob("attempt_*" ) if p.is_dir()) if tdir.exists() else []


def trial_status(root: Path, trial: dict) -> str:
    tdir = trial_dir(root, trial)
    summary = tdir / "trial_status.json"
    if summary.exists():
        record = read_json(summary)
        if record.get("status") == "complete":
            # The complete marker is meaningful only if its data directory remains present.
            selected = record.get("selected_attempt")
            if selected and (tdir / selected / "frames.csv").exists() and (tdir / selected / "imu.csv").exists():
                return "complete"
    attempts = attempt_dirs(tdir)
    if not attempts:
        return "pending"
    last_path = attempts[-1] / "attempt_status.json"
    if not last_path.exists():
        return "interrupted"
    last_status = read_json(last_path).get("status")
    if last_status == "running":
        return "interrupted"
    if last_status == "failed":
        return "failed"
    return "incomplete"


def write_manifest(root: Path, plan: dict) -> None:
    fields = ("id", "environment", "obstacle_condition", "radar_motion", "scenario", "title",
              "repeat", "duration_seconds", "status", "relative_dir")
    import io
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=fields)
    writer.writeheader()
    for t in plan["trials"]:
        row = {k: t.get(k, "") for k in fields}
        row["status"] = trial_status(root, t)
        writer.writerow(row)
    atomic_text(root / "test_manifest.csv", s.getvalue())


def cmd_init(args: argparse.Namespace) -> None:
    root = Path(args.root).expanduser().resolve()
    if plan_path(root).exists():
        raise SystemExit(f"Plan already exists: {plan_path(root)}. Will not overwrite it; use status or run.")
    trials = build_trials(args.repeats, args.duration, args.include_controls, args.omit_general)
    plan = {
        "schema": SCHEMA, "campaign_name": args.name,
        "created_utc": utc_now(), "repetitions": args.repeats,
        "omitted_general_scenario": args.omit_general,
        "duration_seconds": args.duration, "include_background_controls": args.include_controls,
        "trials": trials,
    }
    root.mkdir(parents=True, exist_ok=True)
    write_json(plan_path(root), plan)
    write_manifest(root, plan)
    print(f"Created {len(trials)} trials in {root}")
    print("The plan is immutable. Copy this ENTIRE folder to another computer to resume.")
    print("First trial:", trials[0]["id"])
    print("Last trial: ", trials[-1]["id"])


def selected_trials(plan: dict, args: argparse.Namespace) -> list[dict]:
    trials = plan["trials"]
    if getattr(args, "from_id", None):
        indices = {t["id"]: i for i, t in enumerate(trials)}
        if args.from_id not in indices:
            raise SystemExit(f"Unknown ID '{args.from_id}'. See test_manifest.csv.")
        trials = trials[indices[args.from_id]:]
    env = getattr(args, "only_env", None)
    if env:
        trials = [t for t in trials if t["environment"] == env]
    mode = getattr(args, "only_mode", None)
    if mode:
        trials = [t for t in trials if t["radar_motion"] == mode]
    scen = getattr(args, "only_scenario", None)
    if scen:
        trials = [t for t in trials if t["scenario"] == scen]
    return trials


def cmd_status(args: argparse.Namespace) -> None:
    root = Path(args.root).expanduser().resolve()
    plan = load_plan(root)
    trials = selected_trials(plan, args)
    counts: dict[str, int] = {}
    for t in trials:
        s = trial_status(root, t)
        counts[s] = counts.get(s, 0) + 1
    done = counts.get("complete", 0)
    print(f"Campaign: {plan['campaign_name']} | {done}/{len(trials)} complete in selected scope")
    print("  " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    if args.show_remaining:
        for t in trials:
            s = trial_status(root, t)
            if s != "complete":
                print(f"  {t['id']:<32} {s:<12} {t['title']}")
    write_manifest(root, plan)
    print("Manifest:", root / "test_manifest.csv")


def count_rows(path: Path) -> tuple[int, list[str]]:
    if not path.exists() or path.stat().st_size == 0:
        return 0, []
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return 0, []
        return sum(1 for row in reader if row), header


def validate(attempt: Path, duration: int, imu_hz: float,
             min_frame_fraction: float, min_imu_fraction: float, exit_code: int) -> dict:
    nframes, frame_cols = count_rows(attempt / "frames.csv")
    npoints, point_cols = count_rows(attempt / "points.csv")
    nimu, imu_cols = count_rows(attempt / "imu.csv")
    nominal_frames = duration / 0.055  # Config 04 55 ms frame period
    nominal_imu = duration * imu_hz
    has_raw = (attempt / "frames.bin").exists() and (attempt / "frames.bin").stat().st_size > 0
    checks = {
        "app_exited_successfully": exit_code == 0,
        "radar_frames_csv": "frame_num" in frame_cols,
        "radar_points_csv": "frame_num" in point_cols,
        "imu_csv": "host_monotonic_ns" in imu_cols,
        "raw_radar_packets": has_raw,
        "minimum_radar_frames": nframes >= max(1, int(nominal_frames * min_frame_fraction)),
        "minimum_imu_samples": nimu >= max(1, int(nominal_imu * min_imu_fraction)),
    }
    log_path = attempt / "console.log"
    if log_path.exists():
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        checks["no_imu_worker_failure"] = "IMU WORKER FAILED" not in log_text.upper()
    return {
        "passed": all(checks.values()), "checks": checks,
        "counts": {"frames": nframes, "points": npoints, "imu_samples": nimu},
        "estimated_frame_coverage": round(nframes / nominal_frames, 3) if nominal_frames else 0,
        "estimated_imu_sample_fraction": round(nimu / nominal_imu, 3) if nominal_imu else 0,
        "qa_warnings": (["Low frame coverage; examine packet loss"] if nframes < 0.8 * nominal_frames else [])
        + (["Low IMU sample coverage; examine I2C/feature errors"] if nimu < 0.8 * nominal_imu else []),
        "note": "Threshold checks only; they do not establish target-detection accuracy or clock synchronization.",
    }


def git_revision() -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=True,
                                capture_output=True, text=True, timeout=2)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cmd_run(args: argparse.Namespace) -> None:
    root = Path(args.root).expanduser().resolve()
    plan = load_plan(root)
    app = Path(args.app).expanduser().resolve()
    cfg = Path(args.cfg).expanduser().resolve()
    if not app.is_file():
        raise SystemExit(f"Can't find application: {app}")
    if not cfg.is_file():
        raise SystemExit(f"Can't find config: {cfg}")
    if args.cli == args.data:
        raise SystemExit("CLI and DATA ports must be different.")
    selected = selected_trials(plan, args)
    todo = [t for t in selected if trial_status(root, t) != "complete"]
    if args.max_trials:
        todo = todo[:args.max_trials]
    if not todo:
        print("No incomplete trials in selected scope.")
        return
    print(f"Using app: {app}\nConfig: {cfg} (SHA256 {sha256(cfg)[:16]}...)")
    print(f"Ports: CLI={args.cli}; DATA={args.data}. IMU ENABLED for EVERY trial.")
    print(f"{len(todo)} trial(s) remaining in this run selection.")
    if args.dry_run:
        for t in todo:
            print(f"{t['id']} | {t['title']} | {t['radar_motion']}")
        return
    if not args.auto_next:
        print("Prompts will let you set up the scene, reset radar, and start each recording.")

    attempted = 0
    for t in todo:
        tdir = trial_dir(root, t)
        if trial_status(root, t) == "complete":
            continue
        print("\n" + "=" * 76)
        print(f"[{attempted + 1}/{len(todo)}] {t['id']} | {t['environment']} / {t['obstacle_condition']}")
        print(f"{t['title']} | {t['radar_motion']} | repeat {t['repeat']}")
        print("PROCEDURE:", t["procedure"])
        if t["radar_motion"] == "moving_radar":
            print("IMPORTANT: RADAR AND BNO085 MUST BE RIGIDLY MOUNTED TOGETHER.")
        print("Verify Config 04, check Pi power/USB connection, and reset radar BEFORE every trial.")
        if not args.auto_next:
            try:
                choice = input("ENTER to record, S to skip for now, Q to quit: ").strip().lower()
            except EOFError:
                print("No interactive stdin. Use --auto-next only with a supervised prepared setup.")
                return
            if choice == "q":
                break
            if choice == "s":
                print("Skipped for now; remains pending when you resume.")
                continue
            try:
                operator_notes = input("Optional scene/ground-truth notes (ENTER if none): ").strip()
            except EOFError:
                operator_notes = ""
        else:
            operator_notes = "Automated start; see run protocol"
        tdir.mkdir(parents=True, exist_ok=True)
        prev = attempt_dirs(tdir)
        if prev:
            previous = prev[-1] / "attempt_status.json"
            if previous.exists():
                old = read_json(previous)
                if old.get("status") == "running":
                    old["status"] = "interrupted"
                    old["note"] = "Previous process ended without recording completion; retained for inspection"
                    write_json(previous, old)
        attempt = tdir / f"attempt_{len(prev) + 1:03d}"
        attempt.mkdir(parents=False, exist_ok=False)
        shutil.copy2(cfg, attempt / "expected_cfg.cfg")
        copy_info = {
            "trial": t,
            "attempt": attempt.name,
            "started_utc": utc_now(),
            "operator_notes": operator_notes,
            "computer": platform.node(),
            "python_executable": sys.executable,
            "git_revision": git_revision(),
            "acquisition_app": str(app),
            "acquisition_app_sha256": sha256(app),
            "cli_port": args.cli,
            "data_port": args.data,
            "config_sha256": sha256(cfg),
            "imu_hz_requested": args.imu_hz,
            "timestamp_note": "Radar and IMU receipt timestamps use the host clock; not hardware synchronized",
        }
        write_json(attempt / "capture_info.json", copy_info)
        status = {"status": "running", "started_utc": copy_info["started_utc"]}
        write_json(attempt / "attempt_status.json", status)
        cmd = [sys.executable, "-u", str(app), "--cli", args.cli, "--data", args.data,
               "--cfg", str(cfg), "--out", str(attempt), "--duration", str(t["duration_seconds"]),
               "--imu", "--imu-hz", str(args.imu_hz)]
        print("Starting:", " ".join(cmd))
        result_code = 1
        canceled = False
        start = time.monotonic()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        # Preserve a console log even if the radar/IMU application crashes.
        with (attempt / "console.log").open("w", encoding="utf-8", buffering=1) as log:
            proc = None
            failure_reason = None
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1, env=env)
                assert proc.stdout is not None
                lines: queue.Queue[str | None] = queue.Queue()

                def read_console() -> None:
                    try:
                        for line in proc.stdout:
                            lines.put(line)
                    finally:
                        lines.put(None)

                threading.Thread(target=read_console, daemon=True).start()
                last_output = time.monotonic()
                deadline = start + t["duration_seconds"] + args.timeout_extra
                while True:
                    try:
                        line = lines.get(timeout=0.5)
                    except queue.Empty:
                        line = ""  # No console output in this half-second
                    if line is None:
                        break
                    if line:
                        print(line, end="", flush=True)
                        log.write(line)
                        last_output = time.monotonic()
                    if time.monotonic() > deadline:
                        failure_reason = "capture exceeded overall timeout"
                        break
                    if time.monotonic() - last_output > args.silence_timeout:
                        failure_reason = "no console output (possible radar/IMU disconnect or hung reader)"
                        break
                if failure_reason and proc.poll() is None:
                    print("CAPTURE WATCHDOG:", failure_reason)
                    log.write("CAPTURE WATCHDOG: " + failure_reason + "\n")
                    proc.terminate()
                try:
                    result_code = proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    result_code = proc.wait()
                if failure_reason:
                    result_code = 124
            except KeyboardInterrupt:
                canceled = True
                print("\nInterrupted: preserving partial files; this trial will be resumable.")
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            except OSError as exc:
                msg = f"Could not launch acquisition app: {exc}\n"
                print(msg)
                log.write(msg)
        elapsed = time.monotonic() - start
        assessment = validate(attempt, t["duration_seconds"], args.imu_hz,
                              args.min_frame_fraction, args.min_imu_fraction, result_code)
        if canceled:
            assessment["checks"]["user_completed_capture"] = False
            assessment["passed"] = False
        status = {
            "status": "complete" if assessment["passed"] else "failed",
            "finished_utc": utc_now(), "exit_code": result_code,
            "elapsed_wall_seconds_including_startup": round(elapsed, 2),
            "quality": assessment,
        }
        write_json(attempt / "attempt_status.json", status)
        if assessment["passed"]:
            write_json(tdir / "trial_status.json", {
                "id": t["id"], "status": "complete", "selected_attempt": attempt.name,
                "completed_utc": utc_now(), "quality": assessment,
            })
            print(f"SAVED: {t['id']} -> {attempt} | {assessment['counts']}")
            if assessment["qa_warnings"]:
                print("QUALITY WARNINGS:", "; ".join(assessment["qa_warnings"]))
        else:
            print("TRIAL NOT MARKED COMPLETE. Partial files preserved at", attempt)
            print("Failed checks:", ", ".join(k for k, ok in assessment["checks"].items() if not ok))
            print("Fix radar/IMU and rerun; the next attempt will go to a NEW folder.")
        attempted += 1
        write_manifest(root, plan)
        if canceled:
            return
        if not assessment["passed"] and not args.auto_next:
            answer = input("Press ENTER for next trial, R to retry this trial later, or Q to quit: ").strip().lower()
            if answer == "q" or answer == "r":
                print("Stopped. Run the same command again to retry incomplete trials.")
                break
    print("\nRun complete/stopped. Check status with: study_campaign.py status --root", root)


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Create the immutable campaign plan (run once)")
    init.add_argument("--root", default="campaign_data")
    init.add_argument("--name", default="HooLetTheDogsOut Config04 Radar+IMU Field Study")
    init.add_argument("--repeats", type=int, default=3)
    init.add_argument("--duration", type=int, default=30, help="Seconds per trial")
    init.add_argument("--include-controls", action="store_true", help="Add optional empty-background trials (30 with 3 repeats)")
    init.add_argument("--omit-general", choices=[s[0] for s in GENERAL],
                      help="Explicitly exclude ONE Room/Field scenario to get 180 trials at 3 repeats")
    init.set_defaults(func=cmd_init)
    status = sub.add_parser("status", help="Summarize progress and regenerate manifest CSV")
    status.add_argument("--root", default="campaign_data")
    status.add_argument("--show-remaining", action="store_true")
    for command in ("status", "run"):
        parser = status if command == "status" else sub.add_parser("run", help="Record next incomplete trials, resuming safely")
        if command == "run":
            parser.add_argument("--root", default="campaign_data")
            parser.add_argument("--app", default="pi_radar_imu_pov.py", help="Your WORKING combined radar+BNO085 program")
            parser.add_argument("--cli", required=True, help="Existing working radar CLI serial port")
            parser.add_argument("--data", required=True, help="Existing working radar DATA serial port")
            parser.add_argument("--cfg", required=True, help="Working Config 04 file")
            parser.add_argument("--imu-hz", type=float, default=10.0)
            parser.add_argument("--min-frame-fraction", type=float, default=0.5)
            parser.add_argument("--timeout-extra", type=float, default=75, help="Extra seconds allowed for hardware startup/shutdown")
            parser.add_argument("--silence-timeout", type=float, default=75, help="Kill a hung app after this many seconds without console output")
            parser.add_argument("--min-imu-fraction", type=float, default=0.5)
            parser.add_argument("--max-trials", type=int, default=None)
            parser.add_argument("--auto-next", action="store_true", help="DO NOT PROMPT between trials; only for supervised prepared scenes")
            parser.add_argument("--dry-run", action="store_true", help="Print trial list; do not open hardware")
            parser.set_defaults(func=cmd_run)
        parser.add_argument("--from-id", help="Start at this stable trial ID (inclusive)")
        parser.add_argument("--only-env", choices=[e[0] for e in ENVIRONMENTS])
        parser.add_argument("--only-mode", choices=[m[0] for m in MOTION])
        parser.add_argument("--only-scenario", help="Filter scenario slug e.g. person_side_to_side_8m")
    status.set_defaults(func=cmd_status)
    return p


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    if args.command == "init" and (args.repeats < 1 or args.duration < 5):
        parser.error("--repeats must be >=1 and --duration >=5")
    if args.command == "run":
        if args.imu_hz <= 0 or not 0 < args.min_frame_fraction <= 1 or not 0 < args.min_imu_fraction <= 1:
            parser.error("imu frequency must be positive, and fractions in (0, 1]")
    args.func(args)


if __name__ == "__main__":
    main()
