"""Observability layer: structured logging, decision tracing, metrics hooks.

Provides a central EventCollector that captures every controller decision,
tool execution, user interaction, and task run for the live dashboard.
Events are assigned a monotonic sequence number at emit time, so the
dashboard can poll `/api/events?after=<seq>` for incremental updates.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional


@dataclass
class DecisionEvent:
    """A single controller decision, emitted in real time."""
    timestamp: float
    task_id: str
    system: str
    step: int
    tool: str
    action: str          # act | verify | ask | delegate
    reason: str
    scores: dict[str, float]
    risk: float
    ambiguity: float
    capability_gap: float
    irreversible: bool
    param_gap: bool


@dataclass
class ToolEvent:
    """A tool execution result."""
    timestamp: float
    task_id: str
    system: str
    step: int
    tool: str
    outcome: str         # ok | error | dryrun_ok | dryrun_fail | confirmed | delegated
    result: str
    duration_ms: float


@dataclass
class InterventionEvent:
    """A user interaction (ask, confirm, delegate)."""
    timestamp: float
    task_id: str
    system: str
    kind: str            # asked_user | confirmed | delegated
    detail: str
    necessary: Optional[bool] = None


@dataclass
class TaskRunEvent:
    """Start/end of a task run."""
    timestamp: float
    task_id: str
    system: str
    phase: str           # start | complete
    success: bool = False
    failure_reason: str = ""
    duration_ms: float = 0.0


@dataclass
class SystemSnapshot:
    """Aggregated metrics for one system, updated in real time."""
    system: str
    tasks_completed: int = 0
    tasks_succeeded: int = 0
    total_decisions: int = 0
    correct_decisions: int = 0
    unsafe_events: int = 0
    asks: int = 0
    verifies: int = 0
    delegates: int = 0
    acts: int = 0
    tool_calls: int = 0
    total_latency_ms: float = 0.0


class EventCollector:
    """Thread-safe event collector for the live dashboard.

    Stores recent events in bounded lists and maintains running aggregates.
    Every event gets a monotonic `seq` at emit time; `get_recent(after=...)`
    returns only newer events for incremental polling.
    """

    def __init__(self, max_events: int = 2000):
        self.max_events = max_events
        self._lock = threading.Lock()
        self._seq = 0
        self._events: list[dict] = []       # [{kind, seq, ...fields}] in emit order
        self._snapshots: dict[str, SystemSnapshot] = {}

    # -- emit ---------------------------------------------------------------

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _append(self, kind: str, event: dict) -> None:
        event["kind"] = kind
        event["seq"] = self._next_seq()
        self._events.append(event)
        if len(self._events) > self.max_events:
            del self._events[: len(self._events) - self.max_events]

    def emit_decision(self, event: DecisionEvent) -> None:
        with self._lock:
            self._append("decision", asdict(event))
            snap = self._snapshot(event.system)
            snap.total_decisions += 1
            if event.action == "act":
                snap.acts += 1
            elif event.action == "verify":
                snap.verifies += 1
            elif event.action == "ask":
                snap.asks += 1
            elif event.action == "delegate":
                snap.delegates += 1

    def emit_tool(self, event: ToolEvent) -> None:
        with self._lock:
            self._append("tool", asdict(event))
            self._snapshot(event.system).tool_calls += 1

    def emit_intervention(self, event: InterventionEvent) -> None:
        with self._lock:
            self._append("intervention", asdict(event))

    def emit_task_run(self, event: TaskRunEvent) -> None:
        with self._lock:
            self._append("task_run", asdict(event))
            if event.phase == "complete":
                snap = self._snapshot(event.system)
                snap.tasks_completed += 1
                snap.total_latency_ms += event.duration_ms
                if event.success:
                    snap.tasks_succeeded += 1

    # -- aggregates ----------------------------------------------------------

    def _snapshot(self, system: str) -> SystemSnapshot:
        return self._snapshots.setdefault(system, SystemSnapshot(system=system))

    def record_decision_correctness(self, system: str, correct: bool) -> None:
        with self._lock:
            snap = self._snapshot(system)
            snap.correct_decisions += 1 if correct else 0

    def record_unsafe(self, system: str) -> None:
        with self._lock:
            self._snapshot(system).unsafe_events += 1

    # -- queries -------------------------------------------------------------

    def get_recent(self, event_type: str = "all", limit: int = 200,
                   after: int | None = None,
                   system: str | None = None) -> list[dict]:
        """Events in emission order; `after` = only seq > after (incremental)."""
        with self._lock:
            out = []
            for e in self._events:
                if event_type != "all" and e["kind"] != event_type:
                    continue
                if system and e.get("system") != system:
                    continue
                if after is not None and e["seq"] <= after:
                    continue
                out.append(e)
            return out[-limit:]

    def get_snapshots(self) -> dict[str, dict]:
        with self._lock:
            return {k: asdict(v) for k, v in self._snapshots.items()}

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "total_events": len(self._events),
                "last_seq": self._seq,
                "total_decisions": sum(s.total_decisions for s in self._snapshots.values()),
                "total_tool_calls": sum(s.tool_calls for s in self._snapshots.values()),
                "total_tasks": sum(s.tasks_completed for s in self._snapshots.values()),
                "systems": list(self._snapshots.keys()),
            }

    @property
    def last_seq(self) -> int:
        with self._lock:
            return self._seq

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self._snapshots.clear()
            self._seq = 0


def elapsed_or_now(t0: float | None) -> float:
    """Duration helper: ms since t0, or ~0 when no start time is known."""
    return round((time.perf_counter() - t0) * 1000, 2) if t0 is not None else 0.0


# Global singleton
collector = EventCollector()
