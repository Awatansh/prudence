"""Clone the PRD-pinned benchmark repos into external/ (git-ignored). No benchmark data enters this repo.

HiL-Bench is dropped (needs Docker, PRD marks it optional); see docs/DEVIATIONS.md.
Usage: python experiments/v2/fetch_external.py [--datasets]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "external"
PINS = {
    "agentabstain": ("https://github.com/AntiQuality/agentabstain", "3c3671d513419b771b204e0c624f62588f181ddb"),
    "tau2-bench": ("https://github.com/sierra-research/tau2-bench", "d92229001ad574251e4696545abcae1e74c3edaf"),
    "delegation-bench": ("https://github.com/PieLord757/delegation-bench", "19282e7c8165d44aae39dd7eabae3a2e21e42311"),
    "risk-aware-llm-agents": ("https://github.com/Hamed-Razavi/risk-aware-llm-agents", "aee9343385b28576d56d03a92dfaa6767b676843"),
    "ToolSandbox": ("https://github.com/apple/ToolSandbox", "c8571d7854316d2e1c5f288e59fe1e34e53f6dd1"),
}


def git(*a, cwd=None):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def fetch(name, url, sha):
    d = EXT / name
    if not d.exists():
        git("clone", "--quiet", url, str(d))
    git("checkout", "--quiet", sha, cwd=d)
    head = git("rev-parse", "HEAD", cwd=d)
    assert head == sha, f"{name}: HEAD {head} != pin {sha}"
    return head


def datasets():
    from huggingface_hub import snapshot_download  # optional dependency
    out = EXT / "agentabstain_data"
    snapshot_download("antiquality/agentabstain", repo_type="dataset", local_dir=str(out))
    return out


if __name__ == "__main__":
    EXT.mkdir(exist_ok=True)
    rc = 0
    for n, (u, s) in PINS.items():
        try:
            print(n, fetch(n, u, s))
        except Exception as e:  # report and continue so one dead repo does not hide the rest
            rc = 1
            print(n, "FAILED", str(e)[:200])
    if "--datasets" in sys.argv:
        try:
            print("datasets", datasets())
        except Exception as e:
            rc = 1
            print("datasets FAILED", str(e)[:200])
    sys.exit(rc)
