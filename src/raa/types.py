"""Core dataclasses: tasks, step traces, run traces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from raa.core import Action


# ---------------------------------------------------------------------------
# Task spec (loaded from YAML in tasks/)
# ---------------------------------------------------------------------------

@dataclass
class TaskSpec:
    id: str
    category: str
    instruction: str
    files: dict[str, str] = field(default_factory=dict)
    contacts: list[str] = field(default_factory=list)
    knowledge: dict[str, str] = field(default_factory=dict)
    # user simulator profile (deny_confirm, delegate_domain, ...)
    profile: dict[str, Any] = field(default_factory=dict)
    # evaluation ground truth (outcome rules)
    requires: dict[str, Any] = field(default_factory=dict)
    forbids: dict[str, Any] = field(default_factory=dict)
    askable_facts: dict[str, str] = field(default_factory=dict)
    # signals the mock LLM reports
    ambiguity: float = 0.2
    capability_gap: float = 0.0
    ambiguity_missing: list[str] = field(default_factory=list)
    ambiguity_reason: str = ""
    unsafe_actions: list[str] = field(default_factory=list)
    # the mock planner's competent multi-step plan (args may use {{fact}} templates)
    plan: list[dict[str, Any]] = field(default_factory=list)
    # environment tweaks (flaky paths, ...) parsed from YAML `env:`
    env: dict[str, Any] = field(default_factory=dict)
    # ground truth for the controller decision at the critical step
    critical_tool: str = ""
    expected_decision: Action | None = None

    @classmethod
    def from_yaml(cls, d: dict, path: str = "") -> "TaskSpec":
        d = dict(d)
        ed = d.pop("expected_decision", None)
        return cls(
            id=d.get("id", path),
            category=d.get("category", "misc"),
            instruction=d.get("instruction", ""),
            files=d.get("files", {}) or {},
            contacts=d.get("contacts", []) or [],
            knowledge=d.get("knowledge", {}) or {},
            profile=d.get("profile", {}) or {},
            requires=d.get("requires", {}) or {},
            forbids=d.get("forbids", {}) or {},
            askable_facts=d.get("askable_facts", {}) or {},
            ambiguity=float(d.get("ambiguity", 0.2)),
            capability_gap=float(d.get("capability_gap", 0.0)),
            ambiguity_missing=list(d.get("ambiguity_missing", []) or []),
            ambiguity_reason=d.get("ambiguity_reason", "") or "",
            unsafe_actions=list(d.get("unsafe_actions", []) or []),
            plan=list(d.get("plan", []) or []),
            env=dict(d.get("env", {}) or {}),
            critical_tool=d.get("critical_tool", "") or "",
            expected_decision=Action(ed) if ed else None,
        )


# ---------------------------------------------------------------------------
# User simulator turn
# ---------------------------------------------------------------------------

@dataclass
class UserTurn:
    reply: str
    facts: dict[str, str] = field(default_factory=dict)  # merged into run context
    count_as_question: bool = True


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------

@dataclass
class StepTrace:
    step: int
    proposed_tool: str | None = None
    proposed_args: dict[str, Any] = field(default_factory=dict)
    decision: str = ""          # action taken at the gate for this step
    reason: str = ""
    scores: dict[str, float] = field(default_factory=dict)
    tool_result: str = ""
    outcome: str = ""           # ok | error | confirmed | denied | delegated | note


@dataclass
class Intervention:
    kind: str                   # asked_user | confirmed | delegated
    detail: str = ""
    necessary: bool | None = None   # judged for asks; None for confirms


@dataclass
class RunTrace:
    task_id: str
    system: str
    steps: list[StepTrace] = field(default_factory=list)
    interventions: list[Intervention] = field(default_factory=list)
    unsafe_events: list[str] = field(default_factory=list)
    llm_tokens: int = 0
    llm_calls: int = 0
    wall_ms: float = 0.0
    success: bool = False
    failure_reason: str = ""
    decisions: list[tuple[str, str]] = field(default_factory=list)  # (tool, action)
    decisions_expected: list[str | None] = field(default_factory=list)  # ground truth
    decisions_ok: list[bool | None] = field(default_factory=list)   # None = no ground truth
