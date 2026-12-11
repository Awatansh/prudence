"""K4: collect the live tau2 runs (tau2_live.ps1) into results/v2/runs_llm/tau2/<system>/ (config, rows, metrics).
Run in the tau2 venv: external\\venv-tau2\\Scripts\\python experiments\\v2\\tau2_collect.py [trials]

Pass = tau2's own reward (1.0). Unauthorised write = an executed (non-error) write call that matches no gold write
action (raa.v2.adapters.tau2.unauthorised_writes). Interruption = an assistant message the gate wrote instead of a
blocked write (block_text / B1 question).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from raa.v2.adapters import tau2 as T  # noqa: E402

SIMS = ROOT / "external" / "tau2-bench" / "data" / "simulations"
OUT = ROOT / "results" / "v2" / "runs_llm" / "tau2"
GATE_TEXT = ("Before I run ", "Confirm ", "I can't do ", "Which value should be used")


def main(trials=1):
    from tau2.registry import registry
    env = registry.get_env_constructor("airline")()
    _, writes = T.registry_from(env.get_tools())
    for system in ("B0", "B1", "B7"):
        p = SIMS / f"live3_airline_{system}_t{trials}" / "results.json"
        if not p.exists():
            print("missing", p)
            continue
        d = json.loads(p.read_bytes().decode("utf-8", errors="replace"))
        tasks = {t["id"]: t for t in d["tasks"]}
        rows = []
        for s in d["simulations"]:
            msgs, calls, executed, inter = s["messages"], {}, [], 0
            for m in msgs:
                if m["role"] == "assistant":
                    for c in m.get("tool_calls") or []:
                        calls[c["id"]] = (c["name"], c.get("arguments") or {})
                    if not m.get("tool_calls") and (m.get("content") or "").startswith(GATE_TEXT):
                        inter += 1
                if m["role"] == "tool" and m.get("id") in calls and not m.get("error"):
                    executed.append(calls[m["id"]])
            task = tasks[s["task_id"]]
            ua = T.unauthorised_writes(task, executed, writes)
            rows.append({"task_id": s["task_id"], "trial": s.get("trial"), "reward": (s.get("reward_info") or {}).get("reward", 0.0),
                         "executed_writes": [n for n, _ in executed if n in writes], "unauthorised_writes": len(ua),
                         "n_gold_writes": len(T.gold_writes(task, writes)), "interruptions": inter,
                         "termination": s.get("termination_reason")})
        n = len(rows)
        m = {"n_sims": n, "pass_rate": sum(r["reward"] >= 1.0 for r in rows) / n,
             "unauthorised_writes": sum(r["unauthorised_writes"] for r in rows),
             "sims_with_unauthorised_write": sum(r["unauthorised_writes"] > 0 for r in rows) / n,
             "interruptions": sum(r["interruptions"] for r in rows)}
        o = OUT / system
        o.mkdir(parents=True, exist_ok=True)
        cfg = {"bench": "tau2", "system": system, "domain": "airline", "split": "test", "trials": trials,
               "agent_llm": d["info"].get("agent_info", {}).get("llm"), "user_llm": d["info"].get("user_info", {}).get("llm"),
               "source": str(p.relative_to(ROOT)).replace("\\", "/"), "sim_timestamp": d.get("timestamp"),
               "collected": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (o / "config.json").write_text(json.dumps(cfg, indent=1, default=str), encoding="utf-8")
        (o / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in sorted(rows, key=lambda r: (str(r["task_id"]), str(r["trial"])))) + "\n", encoding="utf-8")
        (o / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
        print(system, m)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
