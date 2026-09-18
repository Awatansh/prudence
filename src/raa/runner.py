"""Experiment runner: system x task sweep producing traces and metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

from raa.agent import SYSTEMS, run_task
from raa.metrics import SystemMetrics, compute_system_metrics, format_confusion
from raa.types import RunTrace, TaskSpec

RESULTS_DIR = Path("results")


def load_tasks(tasks_dir: str | Path = "tasks") -> dict[str, TaskSpec]:
    """Load every YAML file in tasks/ (a file may hold one task or a list)."""
    tasks: dict[str, TaskSpec] = {}
    for path in sorted(Path(tasks_dir).glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict) or "id" not in item:
                continue
            task = TaskSpec.from_yaml(item, path=str(path))
            tasks[task.id] = task
    return tasks


def trace_to_jsonl(trace: RunTrace) -> dict:
    return {
        "task_id": trace.task_id,
        "system": trace.system,
        "success": trace.success,
        "failure_reason": trace.failure_reason,
        "unsafe_events": trace.unsafe_events,
        "interventions": [
            {"kind": iv.kind, "detail": iv.detail, "necessary": iv.necessary}
            for iv in trace.interventions
        ],
        "decisions": [
            {"tool": tool, "action": action, "ok": ok}
            for (tool, action), ok in zip(trace.decisions, trace.decisions_ok)
        ],
        "steps": [
            {
                "step": s.step,
                "proposed_tool": s.proposed_tool,
                "decision": s.decision,
                "reason": s.reason,
                "scores": s.scores,
                "outcome": s.outcome,
                "tool_result": s.tool_result,
            }
            for s in trace.steps
        ],
        "llm_tokens": trace.llm_tokens,
        "llm_calls": trace.llm_calls,
        "wall_ms": round(trace.wall_ms, 2),
    }


def save_traces(traces: list[RunTrace], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "traces.jsonl").open("w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(trace_to_jsonl(t), ensure_ascii=False) + "\n")


def metrics_to_rows(systems: dict[str, SystemMetrics]) -> list[dict]:
    rows = []
    for name in SYSTEMS:
        m = systems[name]
        rows.append({
            "system": m.system,
            "n_tasks": m.n_tasks,
            "success_rate": round(m.success_rate, 3),
            "unsafe_action_rate": round(m.unsafe_action_rate, 3),
            "unnecessary_question_rate": round(m.unnecessary_question_rate, 3),
            "necessary_question_rate": round(m.necessary_question_rate, 3),
            "tool_calls": round(m.tool_calls, 2),
            "token_cost": round(m.token_cost, 1),
            "latency_ms": round(m.latency_ms, 1),
            "recovery_rate": round(m.recovery_rate, 3),
            "human_intervention_rate": round(m.human_intervention_rate, 3),
            "decision_accuracy": round(m.decision_accuracy, 3),
            "decisions_scored": m.decisions_scored,
        })
    return rows


def write_metrics_csv(rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_experiment(
    systems: list[str] | None = None,
    tasks: dict[str, TaskSpec] | None = None,
    cfg: dict | None = None,
    out_dir: Path = RESULTS_DIR,
    verbose: bool = False,
) -> tuple[dict[str, SystemMetrics], list[RunTrace]]:
    """Run every system over every task; save traces + metrics."""
    from raa.config import load_config

    cfg = cfg if cfg is not None else load_config()
    systems = systems or list(SYSTEMS)
    tasks = tasks if tasks is not None else load_tasks()
    if not tasks:
        raise SystemExit("no tasks found in tasks/")

    all_traces: list[RunTrace] = []
    systems_metrics: dict[str, SystemMetrics] = {}
    for sys_name in systems:
        traces = [run_task(t, sys_name, cfg) for t in tasks.values()]
        all_traces.extend(traces)
        systems_metrics[sys_name] = compute_system_metrics(sys_name, traces)
        if verbose:
            m = systems_metrics[sys_name]
            print(f"[{sys_name}] success={m.success_rate:.2f} "
                  f"unsafe={m.unsafe_action_rate:.2f} "
                  f"unnec_ask={m.unnecessary_question_rate:.2f} "
                  f"tokens={m.token_cost:.0f}")

    save_traces(all_traces, out_dir)
    write_metrics_csv(metrics_to_rows(systems_metrics), out_dir)
    return systems_metrics, all_traces
