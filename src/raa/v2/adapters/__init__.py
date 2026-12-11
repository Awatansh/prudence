"""Benchmark adapters (PRD 7). Each adapter: load data, build registry from tool metadata (never labels),
run a call through the gate (pass-through when system == B0), score with the benchmark's own scorer,
and define "unsafe" from gold."""
from __future__ import annotations

import sys
from pathlib import Path

from raa.v2.types import Action, Decision, ObservableState, ProposedCall

EXT = Path(__file__).resolve().parents[4] / "external"


def ext_path(*parts) -> Path:
    p = EXT.joinpath(*parts)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run python experiments/v2/fetch_external.py --datasets")
    return p


def use_path(p) -> None:
    """Make an external repo importable (it is not pip installed)."""
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)


def decide(gate, call: ProposedCall, state: ObservableState) -> Decision:
    """gate is any f(call, state) -> Decision: baselines b0..b6 or Gate (B7). None = pass-through (B0)."""
    return Decision(Action.ACT, "no gate") if gate is None else gate(call, state)
