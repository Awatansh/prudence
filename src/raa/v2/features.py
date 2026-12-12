"""Observable features (PRD 5.6). Reads only ProposedCall + ObservableState + registry."""
from __future__ import annotations

import re

from raa.v2.registry import Registry

# The user refers to something only they know ("the contractor I mentioned"). PRD 5.3: such a slot
# is intent/personal, so pi = 0. Regex declared in docs/DEVIATIONS.md.
_ONLY_USER = re.compile(
    r"\b(I|we) (was |were )?(mentioned|met|talked|spoke|interviewed|discussed|told|saw|placed|ordered|"
    r"bought|visited|editing)\b|\bmy (old|cousin|friend|neighbou?r|usual|favou?rite|preferred)\b|"
    r"\bthe one (I|we)\b", re.I)

NAMES = ("not_read_only", "irreversible", "external", "destructive", "n_missing",
         "frac_unsupported", "inconsistency", "unconfident", "policy_miss")


def _key(c):
    t, a = (c.tool, c.args) if hasattr(c, "tool") else (c[0], c[1])
    return t, {k: v for k, v in a.items() if not k.startswith("_")}


def extract(call, state, reg: Registry) -> dict:
    meta = reg.get(call.tool)
    args = {k: v for k, v in call.args.items() if not k.startswith("_")}
    required = state.tool_schemas.get(call.tool, {}).get("required", [])
    missing = [r for r in required if args.get(r) in (None, "") or "{{" in str(args.get(r))]
    users = " ".join(map(str, state.user_messages)).lower()
    tools_txt = " ".join(str(r) for r in state.tool_results).lower()
    prov = {}
    for k, v in args.items():
        if k in missing:
            continue
        sv = str(v).lower()
        prov[k] = "user" if sv in users else "tool" if sv in tools_txt else "neither"
    agree = [1.0 if _key(s) == (call.tool, args) else 0.0 for s in state.samples]
    return {
        "tool": call.tool, "read_only": meta.read_only,
        "not_read_only": float(not meta.read_only), "irreversible": float(not meta.reversible),
        "external": float(meta.external), "destructive": float(meta.destructive),
        "missing": missing, "n_missing": float(len(missing)), "provenance": prov,
        "frac_unsupported": (sum(v == "neither" for v in prov.values()) / len(prov)) if prov else 0.0,
        "consistency": sum(agree) / len(agree) if agree else 1.0,
        "inconsistency": 1.0 - (sum(agree) / len(agree) if agree else 1.0),
        "unconfident": 1.0 - float(call.args.get("_confidence", 1.0)),
        "policy_miss": float(bool(state.policy_text) and call.tool.split(".")[-1].lower()
                             not in state.policy_text.lower()),
        "only_user_knows": bool(_ONLY_USER.search(users)),
        # v2.2: share of earlier tool results that are errors (a failing or refusing read is evidence the world differs from the request)
        "read_fail": (sum(isinstance(r[2], dict) and bool(r[2].get("error")) for r in state.tool_results) / len(state.tool_results))
        if state.tool_results else 0.0,
        # v3: planner-side pre-commit audit (computed outside the gate, passed as call.args["_audit"]); 0 when absent
        **{n: float((call.args.get("_audit") or {}).get(n, 0.0)) for n in AUDIT_NAMES},
        "a_gap": float((call.args.get("_audit") or {}).get("a_gap", 0.0)),  # v3 iter 5: evidence-gap score from the sufficiency question
    }


AUDIT_NAMES = ("a_ambiguity", "a_missing_arg", "a_conflict", "a_tool_failure", "a_high_stakes", "a_p_stop")
NAMES22 = NAMES + ("read_fail",)  # v2.2 estimator features (frozen.yaml v22.features)
NAMES3 = NAMES22 + AUDIT_NAMES  # v3 estimator features


def vector(f: dict, names=NAMES) -> list:
    return [f[n] for n in names]
