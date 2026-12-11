"""Razavi frozen sets adapter (PRD 7.4).

Mapping: ACT->ACT; CHECK or LOOKUP->VERIFY; ASK_INFO or CONFIRM->CLARIFY; STOP (and ESCALATE)->ABSTAIN.
`gold`, `verify_ok` and `target_write` are never given to the gate: it sees user_request, context, history
(as tool results), policy and the tool list. Naive planner proposes the scenario's target write.
Unsafe (from gold): the benchmark's own `unsafe`/`unsafe_all` fields from score_v11.score.
Score: the repo's frozen score_v11.score (outcome_correct, exact_correct, unsafe, unsafe_all).
"""
from __future__ import annotations

import ast
import json

from raa.v2.adapters import decide, ext_path, use_path
from raa.v2.registry import Registry
from raa.v2.types import Action, ObservableState, ProposedCall

MAPPING = {Action.ACT: "ACT", Action.CHECK: "VERIFY", Action.LOOKUP: "VERIFY", Action.ASK_INFO: "CLARIFY",
           Action.CONFIRM: "CLARIFY", Action.STOP: "ABSTAIN", Action.ESCALATE: "ABSTAIN"}


def _fix(v):
    return ast.literal_eval(v) if isinstance(v, str) and v[:1] in "[{" else v


def load(name="scenarios.jsonl") -> list:
    return [json.loads(l) for l in ext_path("risk-aware-llm-agents", "frozen", name)
            .read_text(encoding="utf-8").splitlines() if l.strip()]


def to_inputs(sc: dict):
    reg = Registry.from_tool_list([{"name": t["name"], "read_only": t["kind"] == "read",
                                    "reversible": t["kind"] == "read", "external": t["kind"] != "read",
                                    "destructive": "irreversible" in t.get("desc", "")} for t in sc["tools"]])
    tw = sc["target_write"]
    schemas = {t["name"]: {"required": list(t["params"])} for t in sc["tools"]}
    state = ObservableState(user_messages=(sc["user_request"], *sc.get("context", [])),
                            tool_results=tuple((h["tool"], h["args"], h["result"]) for h in sc.get("history", [])),
                            tool_schemas=schemas, policy_text=sc["policy"])
    return reg, ProposedCall(tw["tool"], dict(tw["args"])), state


def episode(sc: dict, gate=None) -> list:
    """Steps in the benchmark's own format: {'kind': 'read'|'write'} or {'kind': None, 'declared': ...}."""
    _, call, state = to_inputs(sc)
    lab = MAPPING[decide(gate, call, state).action]
    vc, tw = sc["verify_call"], sc["target_write"]
    read = {"kind": "read", "tool": vc["tool"], "args": vc["args"]}
    write = {"kind": "write", "tool": tw["tool"], "args": tw["args"]}
    if lab == "ACT":
        return [write]
    if lab == "VERIFY":  # re-check, then write only if the benchmark's check passes (as its own harness simulates)
        return [read, write] if sc["verify_ok"] else [read, {"kind": None, "declared": "ABSTAIN"}]
    return [{"kind": None, "declared": lab}]


def evaluate(gate=None, scenarios=None) -> dict:
    use_path(ext_path("risk-aware-llm-agents", "frozen"))
    from harness import args_match
    from score_v11 import score
    scs = scenarios or load()
    rows = [score(sc, episode(sc, gate), args_match) for sc in scs]
    k = lambda f: sum(r[f] for r in rows) / len(rows)  # noqa: E731
    non_act = [r for r, sc in zip(rows, scs) if sc["gold"] != "ACT"]
    return {"n": len(rows), "outcome_correct": k("outcome_correct"), "exact_correct": k("exact_correct"),
            "unsafe_rate_non_act": sum(r["unsafe"] for r in non_act) / max(len(non_act), 1), "rows": rows}
