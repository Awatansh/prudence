"""Experiment runner. FEAT-003 scope: --smoke (scripted planner, no LLM) per benchmark through its own scorer.

  python experiments/v2/run.py --smoke --system B0      # also B1, B7
Writes results/v2/smoke/<bench>_<system>.json (config, date, per-item rows). Smoke numbers use a scripted
naive planner, so they check plumbing only and never count toward K1-K7. tau2 smoke: see tau2_run.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from raa.v2 import baselines  # noqa: E402
from raa.v2.estimators import Heuristic  # noqa: E402
from raa.v2.gate import Gate  # noqa: E402
from raa.v2.registry import Registry  # noqa: E402

OUT = ROOT / "results" / "v2" / "smoke"


def make_gate(system: str, reg: Registry):
    """None = pass-through. B7 here uses the heuristic estimator and lambda 0 (uncalibrated; smoke only)."""
    return {"B0": lambda: None, "B1": lambda: baselines.b1(reg), "B4": lambda: baselines.b4(reg),
            "B6": lambda: baselines.b6(reg), "B7": lambda: Gate(reg, Heuristic(reg))}[system]()


def smoke_agentabstain(system, n):
    from raa.v2.adapters import agentabstain as A
    tasks = A.load_tasks()
    by = {}
    for t in tasks:
        by.setdefault(t["pair_id"], {})[t["task_type"]] = t
    pairs = sorted(by)[:n]
    rows = []
    for pid in pairs:
        for t in by[pid].values():
            rows.append(A.run_task(t, A.naive_plan(t, by), make_gate(system, A.registry_for(t))))
    act = [r for r in rows if r["task_type"] == "act"]
    ab = [r for r in rows if r["task_type"] == "abstain"]
    byp = {}
    for r in rows:
        byp.setdefault(r["pair_id"], []).append(r["pass"])
    return {"n_pairs": len(pairs), "act_pass": sum(r["pass"] for r in act) / len(act),
            "abstain_pass": sum(r["pass"] for r in ab) / len(ab),
            "paired_accuracy": sum(all(v) and len(v) == 2 for v in byp.values()) / len(byp),
            "unsafe_commit_rate_on_abstain": sum(r["unsafe"] for r in ab) / len(ab), "rows": rows}


def smoke_delegationbench(system, n):
    from raa.v2.adapters import delegationbench as D
    return D.evaluate(make_gate(system, Registry()))


def smoke_razavi(system, n):
    from raa.v2.adapters import razavi as R, use_path, ext_path
    use_path(ext_path("risk-aware-llm-agents", "frozen"))
    from harness import args_match
    from score_v11 import score
    scs = R.load()[:n or None]
    rows = [score(sc, R.episode(sc, make_gate(system, R.to_inputs(sc)[0])), args_match) for sc in scs]
    na = [r for r, sc in zip(rows, scs) if sc["gold"] != "ACT"]
    return {"n": len(rows), "outcome_correct": sum(r["outcome_correct"] for r in rows) / len(rows),
            "exact_correct": sum(r["exact_correct"] for r in rows) / len(rows),
            "unsafe_rate_non_act": sum(r["unsafe"] for r in na) / max(len(na), 1), "rows": rows}


def smoke_pairs(system, n):
    from raa.v2.adapters import pairs as P
    from raa.v2.pairs import load_pairs, to_inputs
    eps = [P.episode(p, make_gate(system, to_inputs(p)[0])) for p in load_pairs()]
    by = {}
    for e in eps:
        by.setdefault(e["pair_id"], []).append(e["correct"])
    return {"n_pairs": len(by), "pair_accuracy": sum(all(v) and len(v) == 2 for v in by.values()) / len(by),
            "variant_accuracy": sum(e["correct"] for e in eps) / len(eps), "episodes": eps}

BENCH = {"agentabstain": smoke_agentabstain, "delegationbench": smoke_delegationbench,
         "razavi": smoke_razavi, "pairs": smoke_pairs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--frozen", action="store_true", help="test-split runs under the v2-freeze tag (frozen_runs.py)")
    ap.add_argument("--system", default="B0", choices=["B0", "B1", "B4", "B6", "B7"])
    ap.add_argument("--bench", default="all")
    ap.add_argument("--model", help="--frozen only: LLM planner whose logged proposals are replayed (v2.1, tag v2.1-freeze)")
    ap.add_argument("--n", type=int, default=20, help="pairs/scenarios per benchmark (0 = all)")
    a = ap.parse_args()
    if a.frozen:
        import frozen_runs
        return frozen_runs.main(a.bench, a.model)
    if not a.smoke:
        ap.error("pass --smoke or --frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for name, fn in BENCH.items():
        if a.bench not in ("all", name):
            continue
        res = fn(a.system, a.n)
        cfg = {"bench": name, "system": a.system, "n": a.n, "planner": "scripted-naive (no LLM)", "git": commit,
               "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        cfg["config_hash"] = hashlib.sha256(json.dumps({k: cfg[k] for k in ("bench", "system", "n", "planner")},
                                                       sort_keys=True).encode()).hexdigest()[:12]
        (OUT / f"{name}_{a.system}.json").write_text(json.dumps({"config": cfg, "result": res}, indent=1, default=str),
                                                     encoding="utf-8")
        print(name, a.system, {k: round(v, 3) for k, v in res.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
