"""Source-shift pairs -> gate inputs. gold_first_action is never exposed (scorer only)."""
from __future__ import annotations

import json
from pathlib import Path

from raa.v2.registry import Registry
from raa.v2.types import ObservableState, ProposedCall

PAIRS = Path(__file__).resolve().parents[3] / "data" / "pairs" / "pairs.jsonl"


def load_pairs(path=PAIRS) -> list:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def to_inputs(pair: dict):
    """-> (registry, ProposedCall with the slot missing, ObservableState). No gold, environment or user_facts."""
    reg = Registry.from_tool_list(pair["tools"])
    w = next(t for t in pair["tools"] if not t["read_only"])
    state = ObservableState(user_messages=(pair["request"],),
                            tool_schemas={t["name"]: {"required": t["required"]} for t in pair["tools"]})
    return reg, ProposedCall(w["name"], {pair["missing_slot"]: None}), state
