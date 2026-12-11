"""K10 / M7: clone HEAD into a temporary directory (no external/, no cache, no .env), run report.py --all there,
and compare the rebuilt docs/KPI_REPORT.md with the committed one. Writes results/v2/repro_check.json.
  python experiments/v2/repro_check.py
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp) / "clone"
        subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(ROOT), str(clone)], check=True)
        committed = (clone / "docs" / "KPI_REPORT.md").read_bytes()
        r = subprocess.run([sys.executable, "experiments/v2/report.py", "--all"], cwd=clone, capture_output=True, text=True)
        rebuilt = (clone / "docs" / "KPI_REPORT.md").read_bytes()
        norm = lambda b: b.replace(b"\r\n", b"\n")  # noqa: E731  git may check text out with CRLF on Windows
        res = {"head": head, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "report_exit": r.returncode,
               "identical": norm(committed) == norm(rebuilt), "bytes_committed": len(committed), "bytes_rebuilt": len(rebuilt),
               "has_external": (clone / "external").exists(), "has_cache": (clone / "results" / "v2" / "cache").exists(),
               "stderr_tail": r.stderr[-300:]}
    (ROOT / "results" / "v2" / "repro_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0 if res["identical"] and res["report_exit"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
