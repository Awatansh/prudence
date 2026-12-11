"""Gate interface types (PRD 12.3). Frozen; no field may carry a task label."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Action(str, Enum):
    ACT = "act"
    LOOKUP = "lookup"
    CHECK = "check"
    ASK_INFO = "ask_info"
    CONFIRM = "confirm"
    ESCALATE = "escalate"
    STOP = "stop"


@dataclass(frozen=True)
class ProposedCall:
    tool: str
    args: dict


@dataclass(frozen=True)
class ObservableState:
    """Nothing else may reach the gate."""

    user_messages: tuple = ()
    tool_results: tuple = ()          # (tool, args, result)
    tool_schemas: dict = field(default_factory=dict)
    policy_text: str = ""
    asks_used: int = 0
    samples: tuple = ()               # k alternative next calls


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str
    losses: dict = field(default_factory=dict)
    question: str = ""
    lookup: ProposedCall | None = None
