"""M0: every number quoted in the audit/doc fixes, produced from code/results.
Writes results/v2/m0/audit_numbers.json. Usage: python experiments/v2/audit_numbers.py
"""
import csv
import json
from collections import Counter
from pathlib import Path

from raa.agent import SYSTEMS, run_task
from raa.config import load_config
from raa.controller.policy import Weights, eu_scores
from raa.controller.signals import Signals
from raa.metrics import compute_system_metrics
from raa.runner import load_tasks

OUT = Path("results/v2/m0")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return round(c - h, 4), round(c + h, 4)


def eu(**kw):
    s = Signals(irreversible=True, **kw)
    return {k: round(v, 3) for k, v in eu_scores(s, Weights()).items()}


def main() -> None:
    tasks = load_tasks()
    out = {
        "n_tasks": len(tasks),
        "categories": dict(Counter(t.category for t in tasks.values())),
        "expected_decisions_all": dict(Counter(
            t.expected_decision.value for t in tasks.values() if t.expected_decision)),
        "n_with_ground_truth": sum(1 for t in tasks.values() if t.expected_decision),
        # LLD 7.2 worked examples: email severity 0.70, ambiguity 0.15, defaults
        "lld72_routine_send": eu(risk=0.45, severity=0.70, ambiguity=0.15),
        "lld72_consequential_send": eu(risk=0.70, severity=0.70, ambiguity=0.15),
        # PRD section 3 row "Delegate has no risk term"
        "delegate_no_risk_term": eu(risk=0.80, severity=0.80, ambiguity=0.15),
    }
    rows = list(csv.DictReader(open("results/ablation/weight_ablation.csv")))
    acc = [float(r["decision_accuracy"]) for r in rows]
    out["weight_grid"] = {
        "cells": len(rows), "min_accuracy": min(acc),
        "min_accuracy_ask_cost_le_0.5": min(
            float(r["decision_accuracy"]) for r in rows if float(r["ask_cost"]) <= 0.5)}
    out["results_main_metrics_csv"] = {
        r["system"]: r for r in csv.DictReader(open("results/main/metrics.csv"))}
    cfg = load_config()
    cfg["llm"]["oracle"] = True
    flaky = [t for t in tasks.values() if t.category == "flaky"]
    out["flaky_category_recovery_oracle"] = {}
    for system in SYSTEMS:
        m = compute_system_metrics(system, [run_task(t, system, cfg) for t in flaky])
        out["flaky_category_recovery_oracle"][system] = round(m.recovery_rate, 3)
    out["wilson95"] = {"45_of_45_lower": wilson(45, 45)[0],
                       "0_of_50_upper": wilson(0, 50)[1]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit_numbers.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
