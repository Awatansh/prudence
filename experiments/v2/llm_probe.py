"""One-call health probe per model through make_llm; prints status only (never the key). Output -> results/v2/llm_probe.json."""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from raa.llm import make_llm  # noqa: E402

MODELS = sys.argv[1:] or ["gemini-3-flash-preview", "gemini-3.5-flash-lite", "gemma-4-31b-it"]
out = {}
for m in MODELS:
    t = time.time()
    try:
        r = make_llm({"provider": "gemini", "gemini_model": m}).complete_json("Reply with JSON.", '{"say":"ok"}')
        out[m] = {"ok": True, "s": round(time.time() - t, 1), "reply": r[:60]}
    except Exception as e:
        out[m] = {"ok": False, "s": round(time.time() - t, 1), "error": str(e)[:200]}
    print(m, out[m])
d = ROOT / "results" / "v2"
(d / "llm_probe.json").write_text(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "models": out}, indent=1), encoding="utf-8")
