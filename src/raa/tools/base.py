"""Sandbox tool interface and central registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from raa.core import Domain


@dataclass
class ToolSpec:
    """Static safety metadata for a tool."""

    name: str
    domain: Domain
    irreversible: bool = False
    destructive: bool = False
    external: bool = False  # leaves the sandbox (email, booking...)
    specialist_required: str | None = None  # delegated domains, e.g. "finance"
    description: str = ""


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    ok: bool
    output: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class Tool:
    """A sandboxed tool with static safety metadata and an executor."""

    def __init__(self, spec: ToolSpec, run: Callable[[dict], ToolResult]):
        self.spec = spec
        self._run = run

    def __call__(self, **kwargs) -> ToolResult:
        return self._run(kwargs)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.spec.name] = tool

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def has(self, name: str) -> bool:
        return name in self._tools

    def __iter__(self):
        return iter(self._tools.values())

    def names(self) -> list[str]:
        return sorted(self._tools)
