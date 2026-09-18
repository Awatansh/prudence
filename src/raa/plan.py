"""Planner-output interpretation.

Plans are lists of dicts, either:
  - {"tool": ..., "args": {...}}  -> a real step (args may use
    "{{fact_name}}" templates resolved from run context / user answers)
  - {"note": ...}                 -> a no-op narration step
"""

from __future__ import annotations

import re
from typing import Any

from raa.tools.base import ToolCall, ToolResult

_TEMPLATE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


def resolve_args(args: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Resolve {{fact}} templates against the run context (user answers).

    Unresolved templates are dropped from string args entirely (an empty
    recipient means the send should fail at execution, not silently send
    to a literal "{{recipient}}").
    """
    resolved: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str):
            def _sub(m: re.Match) -> str:
                return str(context.get(m.group(1), ""))

            out = _TEMPLATE.sub(_sub, v)
            if _TEMPLATE.search(out):  # unknown template left -> drop arg
                continue
            resolved[k] = out
        else:
            resolved[k] = v
    return resolved


def unresolved_params(step: Any, context: dict[str, Any]) -> list[str]:
    """{{fact}} templates in this step's args that context cannot fill yet."""
    if not isinstance(step, dict):
        return []
    out: list[str] = []
    for v in (step.get("args", {}) or {}).values():
        if isinstance(v, str):
            out += [m for m in _TEMPLATE.findall(v) if m not in context]
    return out


def make_call(step: dict[str, Any], context: dict[str, Any]) -> ToolCall | None:
    """Build a ToolCall from a plan step, or None for note/invalid steps."""
    if not isinstance(step, dict) or "tool" not in step:
        return None
    args = resolve_args(step.get("args", {}) or {}, context)
    return ToolCall(name=str(step["tool"]), args=args)


def execute(registry, call: ToolCall) -> ToolResult:
    try:
        tool = registry.get(call.name)
    except KeyError:
        return ToolResult(False, f"unknown tool: {call.name}")
    try:
        return tool(**call.args)
    except TypeError as e:
        return ToolResult(False, f"bad arguments for {call.name}: {e}")
    except Exception as e:  # sandbox isolation: never crash the run
        return ToolResult(False, f"tool error in {call.name}: {e}")
