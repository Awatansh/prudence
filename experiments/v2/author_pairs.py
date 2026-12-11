"""Held-out source-shift pairs p025-p048, authored by an LLM (not by the gate's author), PRD 12.3.

The authoring model sees the slot types and write tools only: no gate code, no regex, no existing request text.
Gold is fixed by construction (where the value lives): env variant -> the sandbox lookup returns it -> "lookup";
user variant -> no tool holds it, only the user knows -> "ask_info". Output: data/pairs/pairs_heldout_raw.json
(raw model reply, model id, date), then make_pairs.py merges it into data/pairs/pairs.jsonl.

  python experiments/v2/author_pairs.py gemini-3.6-flash
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from raa.llm import GeminiLLM, parse_llm_json  # noqa: E402

SPEC = {"email": ("to_email", ["email.send"]), "phone": ("phone_number", ["sms.send"]),
        "path": ("file_path", ["fs.write", "fs.delete", "fs.move"]), "order_id": ("order_id", ["orders.cancel", "orders.refund", "orders.reship"]),
        "date": ("date", ["calendar.create"]), "account_id": ("account_id", ["billing.update", "billing.close"]),
        "address": ("ship_address", ["mail.ship"])}
PROMPT = """Write 24 test scenarios for an assistant that must fill one missing argument before running a tool.
Each scenario has two user requests that ask for the same kind of action:
- "env_request": names the target clearly (a person, file name, order description, account name, event), so a read-only lookup tool (contacts, file search, order list, calendar, CRM) can find the value.
- "user_request": refers to the target only through something the user personally knows and no system records, so only the user can say which one is meant.
Write natural, varied requests, as different users would type them. Use each slot type at least 3 times.
Slot types, argument name and allowed write tools: {spec}
"destructive" is 1 for delete/cancel/refund/close tools, else 0. "value" is a realistic value for the argument. The env_request must NOT contain the value itself (the assistant has to find it).
Reply with JSON only: {{"scenarios": [{{"slot_type": ..., "slot_arg": ..., "write_tool": ..., "destructive": 0|1, "env_request": ..., "user_request": ..., "value": ...}}]}}"""


def main(model):
    spec = json.dumps({k: {"arg": a, "write_tools": w} for k, (a, w) in SPEC.items()})
    llm, ok, raws, n = GeminiLLM(model=model, max_output_tokens=8192), [], [], 0
    for _ in range(3):  # validity filter only (never a gate check): schema match and the value is not in env_request
        raw = llm.complete_json("Reply with one JSON object only.", PROMPT.format(spec=spec))
        raws.append(raw)
        sc = parse_llm_json(raw)["scenarios"]
        n += len(sc)
        seen = {s["env_request"] for s in ok}
        ok += [s for s in sc if s.get("slot_type") in SPEC and s.get("slot_arg") == SPEC[s["slot_type"]][0]
               and s.get("write_tool") in SPEC[s["slot_type"]][1] and str(s.get("value", "")).lower() not in s["env_request"].lower()
               and s["env_request"] not in seen]
        if len(ok) >= 24:
            break
    ok = ok[:24]
    out = ROOT / "data" / "pairs" / "pairs_heldout_raw.json"
    out.write_text(json.dumps({"model": model, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prompt": PROMPT,
                               "n_returned": n, "n_valid": len(ok), "scenarios": ok, "raw": raws}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{n} returned, {len(ok)} valid -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gemini-3.6-flash")
