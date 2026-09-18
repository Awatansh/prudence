"""Tiny YAML config loader."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config.yaml"


def load_config(path: str | None = None) -> dict:
    """Load config.yaml (or an explicit path); fill defaults, expand env vars."""
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        raw = f.read()
    data = yaml.safe_load(os.path.expandvars(raw)) or {}

    data.setdefault("llm", {"provider": "mock", "model": "mock-1"})
    data.setdefault(
        "run",
        {"max_steps": 24, "ask_budget": 3, "confirm_budget": 3, "seed": 7},
    )
    data.setdefault("policy", {})
    data["policy"].setdefault(
        "weights",
        {
            "risk_severity": 1.0,
            "verify_overhead": 0.12,
            "confirm_overhead": 0.05,
            "ask_cost": 0.38,
            "delegate_cost": 0.45,
            "verify_effect": 0.55,
            "ask_gain": 0.75,
            "delegate_gain": 0.05,
            "annoyance": 0.04,
        },
    )
    data["policy"].setdefault(
        "thresholds",
        {
            "max_risk_bare_act": 0.55,
            "ambiguity_ask": 0.34,
            "capability_delegate": 0.60,
            "confirm_risk": 0.60,
        },
    )
    data.setdefault("baseline_ask", {"uncertainty_tau": 0.40})
    return data
