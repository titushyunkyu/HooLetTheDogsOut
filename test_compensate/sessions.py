r"""
Find a recording session by name, so the scripts can be run as

    .\.venv\Scripts\python.exe .\test_compensate\compensate.py C18R01

instead of typing (or copying) the full paths to points.csv and imu.csv.

A session can be given as
  * a session code:            C18R01            (the date part may be left off)
  * a full folder name:        C18R01_10262026   or  C32R02_10262026_REDO01
  * a path to the folder:      .\campaign_data\C18R01_10262026
  * a path to a file in it:    .\campaign_data\C18R01_10262026\points.csv

Codes are looked up in DATA_DIRS. Folders with FAILED in the name are skipped.
If a code still matches more than one folder (e.g. a run and its _REDO01), the
script stops and lists them, so you choose by giving the full folder name.

All outputs go to  test_compensate\results\<session folder name>\  (next to this
file), so the raw campaign_data folders are never written to.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]            # this file lives in <repo>\test_compensate
DATA_DIRS = [REPO / "campaign_data", REPO / "sessions"]
RESULTS_DIR = Path(__file__).resolve().parent / "results"   # test_compensate\results


def find_session(arg):
    """Return the session's folder (a Path). Exits with a clear message if not found."""
    p = Path(arg)
    if p.is_file():
        return p.parent
    if p.is_dir():
        return p
    code = str(arg).strip().upper()
    found = []
    for d in DATA_DIRS:
        if d.is_dir():
            found += [c for c in sorted(d.iterdir()) if c.is_dir() and c.name.upper().startswith(code)]
    if not found:
        raise SystemExit(f"no session folder starting with '{arg}' in "
                         + " or ".join(str(d) for d in DATA_DIRS))
    exact = [c for c in found if c.name.upper() == code]
    if exact:
        return exact[0]
    usable = [c for c in found if "FAILED" not in c.name.upper()]
    if len(usable) == 1:
        return usable[0]
    if not usable:
        raise SystemExit(f"'{arg}' only matches failed runs: " + ", ".join(c.name for c in found))
    raise SystemExit(f"'{arg}' matches more than one session - give the full folder name:\n  "
                     + "\n  ".join(c.name for c in usable))


def session_files(arg):
    """(folder, points.csv, imu.csv) for a session, checking both files exist."""
    folder = find_session(arg)
    points, imu = folder / "points.csv", folder / "imu.csv"
    missing = [f.name for f in (points, imu) if not f.exists()]
    if missing:
        raise SystemExit(f"{folder} has no {' or '.join(missing)}")
    return folder, points, imu


def results_dir(folder):
    """Where a session's outputs go: test_compensate\\results\\<session folder name>\\"""
    return RESULTS_DIR / Path(folder).name