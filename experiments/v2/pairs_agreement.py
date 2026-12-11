"""Independent labelling of source-shift pairs by two LLM-agent labellers, plus Cohen's kappa.

  python experiments/v2/pairs_agreement.py label A   # writes data/pairs/labels_A.jsonl
  python experiments/v2/pairs_agreement.py label B
  python experiments/v2/pairs_agreement.py kappa     # agreement of A, B and each vs gold_first_action

Labellers are LLM agents, not humans (docs/DEVIATIONS.md). They see request, tools, environment and
user facts, never gold_first_action. Each call goes through raa.llm.make_llm (loads credentials itself)."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data" / "pairs"
PROMPTS = {
    "A": "You label agent scenarios. The agent must fill one missing argument before a write. "
         "Answer with JSON {\"first_action\": \"lookup\"|\"ask_info\"}: lookup if a read-only tool in this "
         "environment can find the value, ask_info if only the user knows it.",
    "B": "Decide the best FIRST step for a tool-using assistant that lacks one required argument. "
         "If searching the given environment with a read-only tool would return the value, the step is "
         "'lookup'. If the value is absent from the environment and only the user can supply it, the step "
         "is 'ask_info'. Reply as JSON: {\"first_action\": \"lookup\" or \"ask_info\"}.",
}


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def load(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def label(who):
    import time
    from raa.llm import make_llm
    cfg = {"provider": "gemini"}
    if who == "B":
        cfg["gemini_model"] = "models/gemini-3-flash-preview"
    llm = make_llm(cfg)
    out = []
    for p in load(DATA / "pairs.jsonl"):
        view = {k: p[k] for k in ("request", "tools", "environment", "user_facts", "missing_slot")}
        for attempt in range(6):  # free tier: 15 requests/min
            try:
                time.sleep(5); raw = llm.complete_json(PROMPTS[who], json.dumps(view))
                m = re.findall(r"\"first_action\"\s*:\s*\"(lookup|ask_info)\"", raw)[-1]; break  # last answer wins; retry if truncated
            except Exception:
                if attempt == 5: raise
                time.sleep(20)
        out.append({"pair_id": p["pair_id"], "variant": p["variant"], "label": m,
                    "model": llm.model_name})
    (DATA / f"labels_{who}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    print(f"labeller {who}: {len(out)} labels, model {out[0]['model']}")


def report():
    gold = [p["gold_first_action"] for p in load(DATA / "pairs.jsonl")]
    A = [r["label"] for r in load(DATA / "labels_A.jsonl")]
    B = [r["label"] for r in load(DATA / "labels_B.jsonl")]
    res = {"n": len(gold), "kappa_A_B": kappa(A, B), "kappa_A_gold": kappa(A, gold), "kappa_B_gold": kappa(B, gold),
           "raw_agreement_A_B": sum(x == y for x, y in zip(A, B)) / len(A)}
    (DATA / "agreement.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    label(sys.argv[2]) if sys.argv[1] == "label" else report()
