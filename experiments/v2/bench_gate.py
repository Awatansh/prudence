"""K9: gate overhead (p95 <= 20 ms) and zero LLM calls inside the gate. Writes results/v2/bench_gate.json."""
import json
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from raa.v2.estimators import Heuristic  # noqa: E402
from raa.v2.gate import Gate  # noqa: E402
from raa.v2.pairs import load_pairs, to_inputs  # noqa: E402
from raa.llm import LLMClient  # noqa: E402

calls = {"llm": 0, "net": 0}
orig_complete = {}


def _count_llm(cls):
    for name in ("complete_json",):
        if hasattr(cls, name):
            orig_complete[cls] = getattr(cls, name)
            setattr(cls, name, lambda *a, **k: calls.__setitem__("llm", calls["llm"] + 1) or "")


for sub in [LLMClient, *LLMClient.__subclasses__()]:
    _count_llm(sub)
socket.socket.connect = lambda *a, **k: calls.__setitem__("net", calls["net"] + 1)  # any network use is counted

lat = []
items = [(Gate(r, Heuristic(r)), c, s) for r, c, s in map(to_inputs, load_pairs())]
for _ in range(50):
    for g, c, s in items:
        t = time.perf_counter(); g(c, s); lat.append((time.perf_counter() - t) * 1000)
lat.sort()
res = {"n": len(lat), "p50_ms": lat[len(lat) // 2], "p95_ms": lat[int(len(lat) * .95)], "max_ms": lat[-1],
       "llm_calls_in_gate": calls["llm"], "network_connects_in_gate": calls["net"]}
res["pass"] = res["p95_ms"] <= 20 and calls["llm"] == 0 and calls["net"] == 0
out = ROOT / "results" / "v2"; out.mkdir(parents=True, exist_ok=True)
(out / "bench_gate.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
