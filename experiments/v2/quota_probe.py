"""Burst probe: how many calls does a model answer before a 429? Writes results/v2/quota_<model>.json (evidence for DEVIATIONS)."""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from raa.llm import make_llm  # noqa: E402

model, n = sys.argv[1], int(sys.argv[2])
llm = make_llm({"provider": "gemini", "gemini_model": model})
ok, err, t0 = 0, None, time.time()
for i in range(n):
    try:
        llm.complete_json("Reply with JSON.", json.dumps({"n": i}))
        ok += 1
    except Exception as e:
        err = str(e)[:300]
        break
rec = {"model": model, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ok_calls": ok, "asked": n,
       "seconds": round(time.time() - t0, 1), "first_error": err}
(ROOT / "results" / "v2" / f"quota_{model}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
print(rec)
