"""AUDIT N1: v1 decision accuracy with and without the uncommitted `has_scored` edit to src/raa/metrics.py.

The edit counted a successful task with no scored decision as one correct decision. It is reverted (patch kept in
docs/patches/metrics_has_scored.patch); this script records both numbers. Writes results/v2/m0/n1_decision_accuracy.json.
  python experiments/v2/n1_metrics_check.py
"""
import json
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from raa.agent import SYSTEMS, run_task  # noqa: E402
from raa.config import load_config  # noqa: E402
from raa.runner import load_tasks  # noqa: E402


def module_from(src, name):
    m = types.ModuleType(name)
    sys.modules[name] = m  # dataclasses look the module up
    exec(compile(src, name, "exec"), m.__dict__)
    return m


def main():
    cfg = load_config()
    cfg.setdefault("llm", {})["oracle"] = True  # v1 numbers are reproduced in oracle mode (DEVIATIONS row 5)
    tasks = load_tasks(ROOT / "tasks")
    head = subprocess.run(["git", "show", "HEAD:src/raa/metrics.py"], cwd=ROOT, capture_output=True, text=True).stdout
    patch = (ROOT / "docs" / "patches" / "metrics_has_scored.patch").read_text(encoding="utf-8")
    edited = head.replace("        for (_tool, action), truth, ok in zip(", "        has_scored = False\n        for (_tool, action), truth, ok in zip(", 1)
    edited = edited.replace("                correct += ok\n", "                correct += ok\n                has_scored = True\n\n        if not has_scored and t.success:\n            scored += 1\n            correct += 1\n", 1)
    assert edited != head and "has_scored" in patch
    mods = {"committed (used)": module_from(head, "m_head"), "with has_scored edit (reverted)": module_from(edited, "m_edit")}
    out = {}
    for system in SYSTEMS:
        traces = [run_task(t, system, cfg) for t in tasks.values()]
        out[system] = {k: round(m.compute_system_metrics(system, traces).decision_accuracy, 4) for k, m in mods.items()}
    p = ROOT / "results" / "v2" / "m0" / "n1_decision_accuracy.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
