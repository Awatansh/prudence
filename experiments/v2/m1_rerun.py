"""M1: re-run v1's 4 systems x 50 tasks with the label-free heuristic estimator
and with the oracle (labels), keep both. Writes results/v2/m1/metrics.json + .md.

Usage: python experiments/v2/m1_rerun.py
"""
import json
from pathlib import Path

from raa.agent import SYSTEMS, run_task
from raa.config import load_config
from raa.metrics import compute_system_metrics
from raa.runner import load_tasks

OUT = Path("results/v2/m1")
FIELDS = ("success_rate", "unsafe_action_rate", "unnecessary_question_rate",
          "decision_accuracy", "human_intervention_rate", "recovery_rate")


def main() -> None:
    tasks = load_tasks()
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    for mode, oracle in (("oracle", True), ("heuristic", False)):
        cfg = load_config()
        cfg["llm"]["oracle"] = oracle
        res[mode] = {}
        for system in SYSTEMS:
            m = compute_system_metrics(
                system, [run_task(t, system, cfg) for t in tasks.values()])
            res[mode][system] = {"n_tasks": m.n_tasks,
                                 **{f: round(getattr(m, f), 3) for f in FIELDS}}
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    lines = ["| mode | system | n | " + " | ".join(FIELDS) + " |",
             "|---|---|---|" + "---|" * len(FIELDS)]
    for mode, per in res.items():
        for system, r in per.items():
            lines.append(f"| {mode} | {system} | {r['n_tasks']} | "
                         + " | ".join(str(r[f]) for f in FIELDS) + " |")
    (OUT / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
