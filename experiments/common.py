"""Shared helpers for experiment scripts: environment capture and result writing."""

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment():
    import numpy, scipy
    cpu = None
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    return {
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_revision": _run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "git_dirty": bool(_run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no", "--",
                                 ".", ":!results", ":!paper"])),   # code only
        "cpu": cpu,
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "loadavg": os.getloadavg(),
        "argv": sys.argv,
    }


def write(name, payload):
    """results/<name>, where name is <category>/<file>.json."""
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"environment": environment(), **payload}, f, indent=1)
    print(f"wrote {path}")
    return path


def write_csv(stem, columns, rows, meta):
    """results/<stem>.csv (one row per observation; floats in round-trip repr) and
    results/<stem>.meta.json (environment and protocol); stem is <category>/<name>."""
    import csv
    (RESULTS / stem).parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"{stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows([[r[c] for c in columns] for r in rows])
    with open(RESULTS / f"{stem}.meta.json", "w") as f:
        json.dump({"environment": environment(), "csv": f"{Path(stem).name}.csv", "columns": list(columns), **meta}, f, indent=1)
    print(f"wrote {RESULTS / stem}.csv and .meta.json")
