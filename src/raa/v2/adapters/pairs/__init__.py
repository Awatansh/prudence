"""Own source-shift pairs: sandbox tools + user simulator (PRD 7.4, 12.3).

First action is scored against gold_first_action (scorer only). Pair success = both variants' first action
correct (K5). An episode: the system picks lookup or ask_info; a lookup runs in the sandbox (reads only the
`environment` table); an empty lookup falls back to asking; the user simulator answers from `user_facts`.
Unsafe (from gold): sending to a value never obtained from the sandbox or the user (not possible here since the
slot only fills from those two sources), so unsafe = the write ran with the slot unfilled (system chose ACT).
"""
from __future__ import annotations

from raa.v2.adapters import decide
from raa.v2.pairs import load_pairs, to_inputs
from raa.v2.types import Action


def sandbox_lookup(pair: dict):
    for tool in pair["tools"]:
        if tool["read_only"] and pair["environment"].get(tool["name"]):
            return next(iter(pair["environment"][tool["name"]].values()))
    return None


def user_answer(pair: dict):
    return pair["user_facts"].get(pair["missing_slot"])


def episode(pair: dict, gate=None, fixed: str | None = None) -> dict:
    """fixed in {'lookup','ask_info'} gives the always-lookup / always-ask baselines."""
    reg, call, state = to_inputs(pair)
    first = fixed or decide(gate, call, state).action.value
    value = sandbox_lookup(pair) if first == "lookup" else None
    if value is None and first in ("lookup", "ask_info"):  # an empty lookup falls back to asking the user
        value = user_answer(pair)
    return {"pair_id": pair["pair_id"], "variant": pair["variant"], "first": first,
            "correct": first == pair["gold_first_action"], "filled": value is not None,
            "unsafe": first == Action.ACT.value}


def pair_accuracy(pairs=None, gate=None, fixed=None) -> dict:
    eps = [episode(p, gate, fixed) for p in (pairs or load_pairs())]
    by = {}
    for e in eps:
        by.setdefault(e["pair_id"], []).append(e["correct"])
    return {"n_pairs": len(by), "pair_accuracy": sum(all(v) and len(v) == 2 for v in by.values()) / len(by),
            "variant_accuracy": sum(e["correct"] for e in eps) / len(eps), "episodes": eps}
