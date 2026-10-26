#!/usr/bin/env python3
"""Resumable HooLetTheDogsOut radar+BNO085 data-collection campaign.

Test matrix: 60 numbered test cases x N runs (180 for 3 runs).
Each recording is saved in one flat folder named

    C##R##_MMDDYYYY        e.g.  campaign_data/C07R02_10252026/

where C## is the test case number, R## the run number, and MMDDYYYY the
local date the recording was made. Failed or interrupted recordings are kept
and renamed C##R##_MMDDYYYY_FAILED##, so a retry always gets a clean folder.

Runs the team's EXISTING combined Pi application as a child process.
This script does not implement radar parsing, IMU reading, or fusion.

Standard library only. Python 3.10+.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 2

# --- Test matrix -----------------------------------------------------------
# (slug, title, procedure)
GENERAL = (
    ("stationary_person", "Stationary person",
     "One person stays still at a measured range"),
    ("person_forward_back_8m_0deg", "Person moving forward and back (8m, 0°)",
     "Mark 7 and 8 m on boresight; walk toward and away from the radar"),
    ("person_side_to_side_2m", "Person moving side to side, 2m",
     "Walk laterally at roughly constant 2 m range"),
    ("person_side_to_side_4m", "Person moving side to side, 4m",
     "Walk laterally at roughly constant 4 m range"),
    ("person_side_to_side_8m", "Person moving side to side, 8m",
     "Walk laterally at roughly constant 8 m range"),
    ("two_stationary_people", "2 stationary people",
     "Two people stand still at marked, separately recorded positions"),
    ("two_forward_back_8m_pm45deg", "2 people moving forward and back (8m, ±45°)",
     "Each person walks toward/away along the +45° / -45° direction near 8 m"),
    ("two_side_to_side_4m_8m", "2 people moving side to side (4m, 8m)",
     "Two people walk laterally, one at ~4 m and one at ~8 m"),
)
BUILDING = (
    ("person_behind_building", "Moving person behind building",
     "Person moves while occluded by the building; note any line of sight"),
    ("building_corner_into_radar", "Person turning building corner (into radar)",
     "Person comes around the corner into radar view"),
    ("building_corner_away", "Person turning building corner (away from radar)",
     "Person goes around the corner out of radar view"),
)
TREES = (
    ("person_behind_trees", "Moving person behind trees",
     "Person moves behind vegetation; note foliage density and wind"),
    ("tree_corner_into_radar", "Person turning tree corner (into radar)",
     "Person emerges past the tree edge into radar view"),
    ("tree_corner_away", "Person turning tree corner (away from radar)",
     "Person goes past the tree edge out of radar view"),
)
# (environment, radar_motion, obstacle_condition, scenarios) in case-number order
BLOCKS = (
    ("room", "still_radar", "no_obstacles", GENERAL),       # 1-8
    ("room", "still_radar", "obstacles", GENERAL),          # 9-16
    ("room", "moving_radar", "no_obstacles", GENERAL),      # 17-24
    ("room", "moving_radar", "obstacles", GENERAL),         # 25-32
    ("field", "still_radar", "no_obstacles", GENERAL),      # 33-40
    ("field", "moving_radar", "no_obstacles", GENERAL),     # 41-48
    ("building", "still_radar", "building", BUILDING),      # 49-51
    ("building", "moving_radar", "building", BUILDING),     # 52-54
    ("trees", "still_radar", "trees", TREES),               # 55-57
    ("trees", "moving_radar", "trees", TREES),              # 58-60
)
ENVIRONMENTS = ("room", "field", "building", "trees")
MOTIONS = ("still_radar", "moving_radar")
DATA_FILES = ("frames.csv", "points.csv", "imu.csv")


def build_cases() -> list[dict]:
    cases, n = [], 0
    for env, motion, obstacle, scenarios in BLOCKS:
        for slug, title, procedure in scenarios:
            n += 1
            cases.append({"case": n, "environment": env, "radar_motion": motion,
                          "obstacle_condition": obstacle, "scenario": slug,
                          "title": title, "procedure": procedure})
    assert n == 60, n
    return cases


def build_trials(runs: int, duration: int) -> list[dict]:
    """Runs of the same case are consecutive: C01R01, C01R02, C01R03, C02R01..."""
    trials = []
    for c in build_cases():
        for r in range(1, runs + 1):
            trials.append({**c, "run": r, "id": f"C{c['case']:02d}R{r:02d}",
                           "duration_seconds": duration})
    assert len({t["id"] for t in trials}) == len(trials)
    return trials


# --- Small helpers ---------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def date_tag() -> str:
    return datetime.now().strftime("%m%d%Y")  # Pi local date


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(value, encoding="utf-8")
    os.replace(temp, path)


def write_json(path: Path, data: dict) -> None:
    atomic_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- Plan / status ---------------------------------------------------------
def plan_path(root: Path) -> Path:
    return root / "plan.json"


def load_plan(root: Path) -> dict:
    p = plan_path(root)
    if not p.exists():
        raise SystemExit(f"No plan at {p}. First run: init --root {root}")
    plan = read_json(p)
    if plan.get("schema") != SCHEMA:
        raise SystemExit(
            f"{p} was made by the OLD campaign script (different test matrix/folders).\n"
            f"Move it aside (e.g. mv {root} {root}_old) and run init again, or use a new --root.")
    return plan


def recording_dirs(root: Path, trial_id: str) -> list[Path]:
    """Clean recording folders for this ID: C##R##_MMDDYYYY (no _FAILED suffix)."""
    pat = re.compile(rf"^{trial_id}_\d{{8}}$")
    return sorted(p for p in root.glob(f"{trial_id}_*") if p.is_dir() and pat.match(p.name))


def failed_dirs(root: Path, trial_id: str) -> list[Path]:
    return sorted(p for p in root.glob(f"{trial_id}_*_FAILED*") if p.is_dir())


def has_data(folder: Path) -> bool:
    return all((folder / f).exists() for f in DATA_FILES)


def complete_dir(root: Path, trial_id: str) -> Path | None:
    for d in recording_dirs(root, trial_id):
        if read_json(d / "status.json").get("status") == "complete" and has_data(d):
            return d
    return None


def trial_status(root: Path, trial: dict) -> str:
    if complete_dir(root, trial["id"]):
        return "complete"
    if recording_dirs(root, trial["id"]):
        return "interrupted"
    if failed_dirs(root, trial["id"]):
        return "failed"
    return "pending"


def quarantine(folder: Path, reason: str) -> Path:
    """Rename a non-complete recording folder to ..._FAILED## and keep its files."""
    n = 1
    while (folder.parent / f"{folder.name}_FAILED{n:02d}").exists():
        n += 1
    status = read_json(folder / "status.json")
    if status.get("status") in (None, "running"):
        status.update(status="failed", note=reason, marked_utc=utc_now())
        write_json(folder / "status.json", status)
    target = folder.parent / f"{folder.name}_FAILED{n:02d}"
    folder.rename(target)
    return target


def write_manifest(root: Path, plan: dict) -> None:
    fields = ("id", "case", "run", "environment", "radar_motion", "obstacle_condition",
              "title", "duration_seconds", "status", "folder", "failed_attempts")
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=fields)
    w.writeheader()
    for t in plan["trials"]:
        row = {k: t.get(k, "") for k in fields}
        row["status"] = trial_status(root, t)
        done = complete_dir(root, t["id"])
        row["folder"] = done.name if done else ""
        row["failed_attempts"] = len(failed_dirs(root, t["id"]))
        w.writerow(row)
    atomic_text(root / "test_manifest.csv", s.getvalue())


# --- Commands --------------------------------------------------------------
def cmd_init(args: argparse.Namespace) -> None:
    root = Path(args.root).expanduser().resolve()
    if plan_path(root).exists():
        raise SystemExit(f"Plan already exists: {plan_path(root)}. Will not overwrite it.")
    trials = build_trials(args.runs, args.duration)
    plan = {"schema": SCHEMA, "campaign_name": args.name, "created_utc": utc_now(),
            "runs_per_case": args.runs, "duration_seconds": args.duration,
            "folder_naming": "C##R##_MMDDYYYY (local recording date)", "trials": trials}
    root.mkdir(parents=True, exist_ok=True)
    write_json(plan_path(root), plan)
    write_manifest(root, plan)
    print(f"Created 60 cases x {args.runs} runs = {len(trials)} trials in {root}")
    print("First:", trials[0]["id"], "-", trials[0]["title"])
    print("Last: ", trials[-1]["id"], "-", trials[-1]["title"])


def parse_cases(text: str | None) -> set[int] | None:
    """'7' or '1-8' or '1-8,17,20-24'."""
    if not text:
        return None
    out: set[int] = set()
    for part in text.split(","):
        part = part.strip().upper().lstrip("C")
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b.lstrip("C")) + 1))
        elif part:
            out.add(int(part))
    return out


def selected_trials(plan: dict, args: argparse.Namespace) -> list[dict]:
    trials = plan["trials"]
    start = getattr(args, "from_id", None)
    if start:
        start = start.strip().upper()
        if re.fullmatch(r"C\d{2}", start):
            start += "R01"
        ids = [t["id"] for t in trials]
        if start not in ids:
            raise SystemExit(f"Unknown ID '{start}'. Use e.g. C07 or C07R02.")
        trials = trials[ids.index(start):]
    cases = parse_cases(getattr(args, "cases", None))
    if cases:
        trials = [t for t in trials if t["case"] in cases]
    if getattr(args, "only_env", None):
        trials = [t for t in trials if t["environment"] == args.only_env]
    if getattr(args, "only_mode", None):
        trials = [t for t in trials if t["radar_motion"] == args.only_mode]
    return trials


def cmd_status(args: argparse.Namespace) -> None:
    root = Path(args.root).expanduser().resolve()
    plan = load_plan(root)
    trials = selected_trials(plan, args)
    counts: dict[str, int] = {}
    for t in trials:
        s = trial_status(root, t)
        counts[s] = counts.get(s, 0) + 1
    print(f"Campaign: {plan['campaign_name']} | {counts.get('complete', 0)}/{len(trials)} complete")
    print("  " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    if args.show_remaining:
        for t in trials:
            s = trial_status(root, t)
            if s != "complete":
                print(f"  {t['id']}  {s:<11} {t['environment']}/{t['radar_motion']}/"
                      f"{t['obstacle_condition']}  {t['title']}")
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


def validate(folder: Path, duration: int, imu_hz: float,
             min_frame_fraction: float, min_imu_fraction: float, exit_code: int) -> dict:
    nframes, frame_cols = count_rows(folder / "frames.csv")
    npoints, point_cols = count_rows(folder / "points.csv")
    nimu, imu_cols = count_rows(folder / "imu.csv")
    nominal_frames = duration / 0.055  # Config 04: 55 ms frame period
    nominal_imu = duration * imu_hz
    raw = folder / "frames.bin"
    checks = {
        "app_exited_successfully": exit_code == 0,
        "radar_frames_csv": "frame_num" in frame_cols,
        "radar_points_csv": "frame_num" in point_cols,
        "imu_csv": "host_monotonic_ns" in imu_cols,
        "raw_radar_packets": raw.exists() and raw.stat().st_size > 0,
        "minimum_radar_frames": nframes >= max(1, int(nominal_frames * min_frame_fraction)),
        "minimum_imu_samples": nimu >= max(1, int(nominal_imu * min_imu_fraction)),
    }
    log_path = folder / "console.log"
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="replace").upper()
        checks["no_imu_worker_failure"] = "IMU WORKER FAILED" not in text
        checks["no_radar_worker_failure"] = "RADAR WORKER FAILED" not in text
    return {
        "passed": all(checks.values()), "checks": checks,
        "counts": {"frames": nframes, "points": npoints, "imu_samples": nimu},
        "estimated_frame_coverage": round(nframes / nominal_frames, 3) if nominal_frames else 0,
        "estimated_imu_sample_fraction": round(nimu / nominal_imu, 3) if nominal_imu else 0,
        "qa_warnings": (["Low frame coverage; examine packet loss"] if nframes < 0.8 * nominal_frames else [])
        + (["Low IMU sample coverage; examine I2C/feature errors"] if nimu < 0.8 * nominal_imu else []),
        "note": "Threshold checks only; they do not establish detection accuracy or clock sync.",
    }


def git_revision() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=True,
                           capture_output=True, text=True, timeout=2)
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def record(cmd: list[str], folder: Path, duration: float, args) -> tuple[int, bool]:
    """Run the acquisition app, mirror its output to console.log. Returns (exit_code, canceled)."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    result_code, canceled = 1, False
    with (folder / "console.log").open("w", encoding="utf-8", buffering=1) as log:
        proc = None
        failure = None
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1, env=env)
            lines: queue.Queue[str | None] = queue.Queue()

            def reader() -> None:
                try:
                    for line in proc.stdout:
                        lines.put(line)
                finally:
                    lines.put(None)

            threading.Thread(target=reader, daemon=True).start()
            start = last = time.monotonic()
            deadline = start + duration + args.timeout_extra
            while True:
                try:
                    line = lines.get(timeout=0.5)
                except queue.Empty:
                    line = ""
                if line is None:
                    break
                if line:
                    print(line, end="", flush=True)
                    log.write(line)
                    last = time.monotonic()
                if time.monotonic() > deadline:
                    failure = "capture exceeded overall timeout"
                    break
                if time.monotonic() - last > args.silence_timeout:
                    failure = "no console output (possible radar/IMU disconnect or hung reader)"
                    break
            if failure and proc.poll() is None:
                print("CAPTURE WATCHDOG:", failure)
                log.write("CAPTURE WATCHDOG: " + failure + "\n")
                proc.terminate()
            try:
                result_code = proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                result_code = proc.wait()
            if failure:
                result_code = 124
        except KeyboardInterrupt:
            canceled = True
            print("\nInterrupted: keeping partial files; this test stays incomplete.")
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
    return result_code, canceled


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
    todo = [t for t in selected_trials(plan, args) if trial_status(root, t) != "complete"]
    if args.max_trials:
        todo = todo[:args.max_trials]
    if not todo:
        print("No incomplete tests in selected scope.")
        return
    print(f"Using app: {app}\nConfig: {cfg} (SHA256 {sha256(cfg)[:16]}...)")
    print(f"Ports: CLI={args.cli}; DATA={args.data}. IMU ENABLED for EVERY test. Duration {args.duration:g} s.")
    print(f"{len(todo)} test(s) remaining in this selection. Saving to {root}/C##R##_{date_tag()}")
    if args.dry_run:
        for t in todo:
            print(f"{t['id']} | {t['environment']}/{t['radar_motion']}/{t['obstacle_condition']} | {t['title']}")
        return

    stop_all = False
    for i, t in enumerate(todo, 1):
        if stop_all:
            break
        if trial_status(root, t) == "complete":
            continue
        duration = args.duration or t["duration_seconds"]
        attempt_here = 0
        while True:                      # loops again only when you choose R (redo now)
            attempt_here += 1
            print("\n" + "=" * 76)
            print(f"[{i}/{len(todo)}] {t['id']}  (case {t['case']}, run {t['run']})"
                  + (f"  -- REDO #{attempt_here - 1}" if attempt_here > 1 else ""))
            print(f"{t['environment'].upper()} | {t['radar_motion']} | {t['obstacle_condition']} | {duration:g} s")
            print(f"{t['title']}")
            print("PROCEDURE:", t["procedure"])
            if t["radar_motion"] == "moving_radar":
                print("IMPORTANT: RADAR AND BNO085 MUST BE RIGIDLY MOUNTED TOGETHER.")
            print("Verify Config 04, check Pi power/USB connection, and reset radar BEFORE every test.")
            if not args.auto_next:
                try:
                    choice = input("ENTER to record, S to skip for now, Q to quit: ").strip().lower()
                except EOFError:
                    print("No interactive stdin. Use --auto-next only with a supervised prepared setup.")
                    return
                if choice == "q":
                    stop_all = True
                    break
                if choice == "s":
                    print("Skipped for now; still pending when you resume.")
                    break
                try:
                    notes = input("Optional scene/ground-truth notes (ENTER if none): ").strip()
                except EOFError:
                    notes = ""
            else:
                notes = "Automated start; see run protocol"

            # Any leftover clean-named folder for this ID is an unfinished attempt: keep it, rename it.
            for leftover in recording_dirs(root, t["id"]):
                moved = quarantine(leftover, "Previous attempt did not finish; kept for inspection")
                print("Kept unfinished earlier attempt as", moved.name)

            folder = root / f"{t['id']}_{date_tag()}"
            folder.mkdir(parents=True, exist_ok=False)
            info = {
                "test_id": t["id"], "folder": folder.name, "trial": t,
                "duration_seconds_used": duration,
                "started_utc": utc_now(), "operator_notes": notes,
                "computer": platform.node(), "python_executable": sys.executable,
                "git_revision": git_revision(), "acquisition_app": str(app),
                "acquisition_app_sha256": sha256(app), "cli_port": args.cli,
                "data_port": args.data, "config_file": cfg.name, "config_sha256": sha256(cfg),
                "imu_hz_requested": args.imu_hz,
                "timestamp_note": "Radar and IMU receipt timestamps use the host clock; not hardware synchronized",
            }
            write_json(folder / "capture_info.json", info)
            write_json(folder / "status.json", {"status": "running", "started_utc": info["started_utc"]})

            # The acquisition app accepts an existing folder as long as it has no data files yet.
            cmd = [sys.executable, "-u", str(app), "--cli", args.cli, "--data", args.data,
                   "--cfg", str(cfg), "--out", str(folder), "--duration", str(duration),
                   "--imu", "--imu-hz", str(args.imu_hz), "--label", t["id"]]
            print("Starting:", " ".join(cmd))
            start = time.monotonic()
            code, canceled = record(cmd, folder, duration, args)
            assessment = validate(folder, duration, args.imu_hz,
                                  args.min_frame_fraction, args.min_imu_fraction, code)
            if canceled:
                assessment["checks"]["user_completed_capture"] = False
                assessment["passed"] = False
            write_json(folder / "status.json", {
                "status": "complete" if assessment["passed"] else "failed",
                "started_utc": info["started_utc"], "finished_utc": utc_now(), "exit_code": code,
                "duration_seconds_used": duration,
                "elapsed_wall_seconds_including_startup": round(time.monotonic() - start, 2),
                "quality": assessment,
            })
            if assessment["passed"]:
                print(f"SAVED: {t['id']} -> {folder} | {assessment['counts']}")
                if assessment["qa_warnings"]:
                    print("QUALITY WARNINGS:", "; ".join(assessment["qa_warnings"]))
            else:
                moved = quarantine(folder, "failed validation")
                print("TEST NOT MARKED COMPLETE. Partial files kept at", moved)
                print("Failed checks:", ", ".join(k for k, ok in assessment["checks"].items() if not ok))
            write_manifest(root, plan)
            if canceled:
                return
            if args.auto_next:
                break

            # ---- Redo prompt after every recording ----
            if assessment["passed"]:
                prompt = "ENTER = keep & next test,  R = REDO this test now,  Q = keep & quit: "
            else:
                prompt = "R = retry this test now (ENTER also retries),  N = next test,  Q = quit: "
            try:
                answer = input(prompt).strip().lower()
            except EOFError:
                answer = "q"
            if answer == "q":
                stop_all = True
                break
            if assessment["passed"]:
                if answer == "r":
                    reason = input("Reason for redo (ENTER to skip): ").strip()
                    kept = mark_redo(folder, reason)
                    write_manifest(root, plan)
                    print(f"Old recording kept as {kept.name}. Set up the scene again.")
                    continue
                break                    # keep it, go to next test
            if answer == "n":
                print("Left incomplete; it will come up again next time you run.")
                break
            continue                     # failed -> retry now
    write_manifest(root, plan)
    print("\nRun complete/stopped. Check progress with: study_campaign.py status --root", root)


def mark_redo(folder: Path, reason: str = "") -> Path:
    """Rename a completed recording to ..._REDO## (kept, no longer counts as complete)."""
    n = 1
    while (folder.parent / f"{folder.name}_REDO{n:02d}").exists():
        n += 1
    status = read_json(folder / "status.json")
    status.update(redo_requested_utc=utc_now(), redo_reason=reason)
    write_json(folder / "status.json", status)
    target = folder.parent / f"{folder.name}_REDO{n:02d}"
    folder.rename(target)
    return target


def cmd_redo(args: argparse.Namespace) -> None:
    """Set completed tests back to pending. Old data is KEPT, renamed ..._REDO##."""
    root = Path(args.root).expanduser().resolve()
    plan = load_plan(root)
    ids = [t["id"] for t in plan["trials"]]
    wanted: list[str] = []
    for item in args.ids:
        item = item.strip().upper()
        if re.fullmatch(r"C\d{2}", item):          # C07 -> all runs of case 7
            wanted += [i for i in ids if i.startswith(item + "R")]
        elif item in ids:
            wanted.append(item)
        else:
            raise SystemExit(f"Unknown test '{item}'. Use e.g. C07 or C07R02.")
    for tid in wanted:
        folders = recording_dirs(root, tid)
        if not folders:
            print(f"{tid}: nothing recorded yet (already pending/failed) - it will be recorded on the next run.")
            continue
        for folder in folders:
            target = mark_redo(folder, args.reason or "")
            print(f"{tid}: old recording kept as {target.name}; test is pending again.")
    write_manifest(root, plan)
    print("Now run the normal 'run' command (add --cases or --from-id to jump straight to it).")


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Create the 60-case plan (run once)")
    init.add_argument("--root", default="campaign_data")
    init.add_argument("--name", default="HooLetTheDogsOut Config04 Radar+IMU Field Study")
    init.add_argument("--runs", type=int, default=3, help="Runs per test case (3 -> 180 tests)")
    init.add_argument("--duration", type=int, default=15, help="Seconds per test")
    init.set_defaults(func=cmd_init)

    status = sub.add_parser("status", help="Summarize progress and regenerate test_manifest.csv")
    status.add_argument("--root", default="campaign_data")
    status.add_argument("--show-remaining", action="store_true")
    status.set_defaults(func=cmd_status)

    run = sub.add_parser("run", help="Record the next incomplete tests, resuming safely")
    run.add_argument("--root", default="campaign_data")
    run.add_argument("--app", default="pi_radar_imu_live.py", help="Working combined radar+BNO085 program")
    run.add_argument("--cli", required=True, help="Radar CLI serial port")
    run.add_argument("--data", required=True, help="Radar DATA serial port")
    run.add_argument("--cfg", required=True, help="Working Config 04 file")
    run.add_argument("--imu-hz", type=float, default=10.0)
    run.add_argument("--duration", type=float, default=15,
                     help="Seconds per test (overrides the value stored in plan.json)")
    run.add_argument("--min-frame-fraction", type=float, default=0.5)
    run.add_argument("--min-imu-fraction", type=float, default=0.5)
    run.add_argument("--timeout-extra", type=float, default=75, help="Extra seconds for hardware startup/shutdown")
    run.add_argument("--silence-timeout", type=float, default=75, help="Kill a hung app after this many silent seconds")
    run.add_argument("--max-trials", type=int, default=None)
    run.add_argument("--auto-next", action="store_true", help="Do not prompt between tests (supervised only)")
    run.add_argument("--dry-run", action="store_true", help="Print the test list; do not open hardware")
    run.set_defaults(func=cmd_run)

    redo = sub.add_parser("redo", help="Mark completed tests to be recorded again (old data kept as _REDO##)")
    redo.add_argument("ids", nargs="+", help="Test IDs, e.g. C07R02 C07R03, or C07 for all runs of case 7")
    redo.add_argument("--root", default="campaign_data")
    redo.add_argument("--reason", help="Optional note, e.g. 'person walked out of frame'")
    redo.set_defaults(func=cmd_redo)

    for parser in (status, run):
        parser.add_argument("--from-id", help="Start at this test, e.g. C07 or C07R02")
        parser.add_argument("--cases", help="Only these case numbers, e.g. 7 or 1-8 or 1-8,17-24")
        parser.add_argument("--only-env", choices=ENVIRONMENTS)
        parser.add_argument("--only-mode", choices=MOTIONS)
    return p


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    if args.command == "init" and (args.runs < 1 or args.duration < 5):
        parser.error("--runs must be >=1 and --duration >=5")
    if args.command == "run":
        if args.duration < 5:
            parser.error("--duration must be >= 5 seconds")
        if args.imu_hz <= 0 or not 0 < args.min_frame_fraction <= 1 or not 0 < args.min_imu_fraction <= 1:
            parser.error("IMU rate must be positive, and fractions in (0, 1]")
    args.func(args)


if __name__ == "__main__":
    main()
