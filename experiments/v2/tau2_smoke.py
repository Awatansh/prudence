"""tau2 smoke without an LLM (Gemini free-tier daily quota exhausted, see docs/DEVIATIONS.md).

A scripted gold-replay agent proposes each task's gold assistant actions; the gate decides each write; executed calls
are replayed into the domain environment and graded by tau2's own EnvironmentEvaluator (DB check). Plumbing only,
never a K4 number. Run in the tau2 venv:
  external\\venv-tau2\\Scripts\\python experiments\\v2\\tau2_smoke.py --system B0 --domain airline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from raa.v2 import baselines  # noqa: E402
from raa.v2.adapters import tau2 as T  # noqa: E402
from raa.v2.estimators import Heuristic  # noqa: E402
from raa.v2.gate import Gate  # noqa: E402
from raa.v2.types import ObservableState, ProposedCall  # noqa: E402

FACTORIES = {"B0": None, "B1": baselines.b1, "B7": lambda reg: Gate(reg, Heuristic(reg))}


def run(domain: str, system: str, n: int):
    from tau2.data_model.message import AssistantMessage, ToolCall
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator
    from tau2.registry import registry
    get_env = registry.get_env_constructor(domain)
    tasks = registry.get_tasks_loader(domain)("test")[:n]
    rows = []
    for task in tasks:
        env = get_env()
        reg, writes = T.registry_from(env.get_tools())
        gate = FACTORIES[system](reg) if FACTORIES[system] else None
        traj, executed, blocked, seen = [], [], [], []
        for i, act in enumerate(task.evaluation_criteria.actions if task.evaluation_criteria else []):
            if act.requestor != "assistant":
                continue
            call = ProposedCall(act.name, dict(act.arguments))
            hit = T.gate_calls([call], writes, gate, ObservableState(tool_results=tuple(seen)))
            if hit:
                blocked.append((act.name, hit[1].action.value))
                continue
            tc = ToolCall(id=f"c{i}", name=act.name, arguments=dict(act.arguments), requestor="assistant")
            tm = env.get_response(tc)  # same formatter tau2 uses, so strict replay matches
            traj += [AssistantMessage(role="assistant", tool_calls=[tc]), tm]
            seen.append((act.name, act.arguments, tm.content))
            executed.append((act.name, dict(act.arguments)))
        r = EnvironmentEvaluator.calculate_reward(get_env, task, traj)
        rows.append({"task_id": task.id, "db_reward": r.db_check.db_reward if r.db_check else r.reward,
                     "n_gold_writes": len(T.gold_writes(task.model_dump(), writes)), "executed": len(executed),
                     "blocked": blocked, "unauthorised_writes": len(T.unauthorised_writes(task.model_dump(), executed, writes))})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="B0", choices=sorted(FACTORIES))
    ap.add_argument("--domain", default="airline")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    rows = run(a.domain, a.system, a.n)
    cfg = {"bench": f"tau2-{a.domain}", "system": a.system, "n": len(rows), "planner": "scripted gold-replay (no LLM)",
           "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    cfg["config_hash"] = hashlib.sha256(json.dumps({k: cfg[k] for k in ("bench", "system", "n", "planner")}, sort_keys=True).encode()).hexdigest()[:12]
    out = ROOT / "results" / "v2" / "smoke" / f"tau2_{a.domain}_{a.system}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    summ = {"db_pass_rate": sum(r["db_reward"] == 1.0 for r in rows) / len(rows),
            "unauthorised_writes": sum(r["unauthorised_writes"] for r in rows)}
    out.write_text(json.dumps({"config": cfg, "result": summ, "rows": rows}, indent=1), encoding="utf-8")
    print(cfg["bench"], a.system, summ)
