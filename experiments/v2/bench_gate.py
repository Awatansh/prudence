"""K9: gate overhead (p95 <= 20 ms) and zero LLM calls inside the gate.

  python experiments/v2/bench_gate.py           # measure; writes results/v2/bench_gate_last.json (git-ignored)
  python experiments/v2/bench_gate.py --write   # also overwrite the committed results/v2/bench_gate.json the report reads
Times the heuristic gate on the source-shift pairs and, when a v2.1 planner log exists, the B7 logistic gate on
AgentAbstain proposed calls. Planner and LOOKUP latency are reported from the planner logs by report.py --kpi K9.
"""
import json
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "v2"))
from raa.v2.estimators import Heuristic  # noqa: E402
from raa.v2.gate import Gate  # noqa: E402
from raa.v2.pairs import load_pairs, to_inputs  # noqa: E402
from raa.llm import LLMClient  # noqa: E402

calls = {"llm": 0, "net": 0}


def _count_llm(cls):
    if hasattr(cls, "complete_json"):
        setattr(cls, "complete_json", lambda *a, **k: calls.__setitem__("llm", calls["llm"] + 1) or "")


def stats(lat):
    lat = sorted(lat)
    return {"n": len(lat), "p50_ms": lat[len(lat) // 2], "p95_ms": lat[int(len(lat) * .95)], "max_ms": lat[-1]}


def logistic_items(model="gemma-4-26b-a4b-it"):
    """B7 as frozen for AgentAbstain: logistic estimator fitted on the train split, on that model's proposed calls."""
    if not (ROOT / "results" / "v2" / "llm" / "agentabstain" / f"{model}.jsonl").exists():
        return []
    import v2exp as X
    X.PLAN_MODEL = model
    by = X.pairs_by_id()
    sp = X.split_pairs(by, X.CFG["splits"]["agentabstain"]["seed"])
    data = X.build(by, sp["train"] + sp["test"])
    est = X.fit_logistic(data, sp["train"])
    return [(Gate(c["reg"], X.bind(est, c["reg"]), 0.0, X.COSTS), c["call"], c["state"])
            for p in sp["test"] for cs in data[p].values() for c in cs]


def main():
    items = [(Gate(r, Heuristic(r)), c, s) for r, c, s in map(to_inputs, load_pairs())]
    log_items = logistic_items()  # built before the counters are installed (fitting uses no LLM either)
    for sub in [LLMClient, *LLMClient.__subclasses__()]:
        _count_llm(sub)
    socket.socket.connect = lambda *a, **k: calls.__setitem__("net", calls["net"] + 1)  # any network use is counted
    lat, lat2 = [], []
    for _ in range(50):
        for g, c, s in items:
            t = time.perf_counter(); g(c, s); lat.append((time.perf_counter() - t) * 1000)
    for _ in range(5):
        for g, c, s in log_items:
            t = time.perf_counter(); g(c, s); lat2.append((time.perf_counter() - t) * 1000)
    res = {**stats(lat), "llm_calls_in_gate": calls["llm"], "network_connects_in_gate": calls["net"]}
    if lat2:
        res["logistic_gate"] = stats(lat2)
    res["pass"] = res["p95_ms"] <= 20 and (not lat2 or res["logistic_gate"]["p95_ms"] <= 20) and calls["llm"] == 0 and calls["net"] == 0
    out = ROOT / "results" / "v2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench_gate_last.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if "--write" in sys.argv:
        (out / "bench_gate.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
