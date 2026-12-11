"""Run tau2-bench with a PRUDENCE-gated agent. Use the tau2 venv (Python 3.12), from the repo root:

  external\\venv-tau2\\Scripts\\python experiments\\v2\\tau2_run.py --system B1 -- --domain airline \\
      --agent-llm gemini/gemini-3-flash-preview --user-llm gemini/gemini-3-flash-preview --num-tasks 2 --num-trials 1 \\
      --save-to smoke_airline_B1

Everything after `--` goes to `tau2 run` unchanged. The gate API key is read from .env by raa.llm and never printed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from raa import llm as _llm  # noqa: E402
from raa.v2 import baselines  # noqa: E402
from raa.v2.adapters import tau2 as T  # noqa: E402
from raa.v2.estimators import Heuristic  # noqa: E402
from raa.v2.gate import Gate  # noqa: E402

FACTORIES = {"B0": None, "B1": baselines.b1, "B7": lambda reg: Gate(reg, Heuristic(reg))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="B0", choices=sorted(FACTORIES))
    a, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    _llm._load_dotenv()  # exports GEMINI_API_KEY for litellm; never printed
    name = T.register(a.system, FACTORIES[a.system])
    from tau2.cli import main as tau2_main
    sys.argv = ["tau2", "run", "--agent", name, *rest]
    tau2_main()


if __name__ == "__main__":
    main()
