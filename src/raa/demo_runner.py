"""Demo runner: Gemini-1.5-flash live API run on a curated 10-task subset.

Design goals
------------
- Stay within free-tier limits: 15 RPM -> enforce 5 s between LLM calls
- Pick 1-2 tasks from each major category for diversity
- Run only the *adaptive* system (our best) to minimise API calls
- Persist results to results/demo/ for the demo dashboard
- Emit live events to the same collector so the demo feed is real-time
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

from raa.agent import run_task
from raa.config import load_config
from raa.llm import GeminiLLM, LLMError
from raa.metrics import compute_system_metrics
from raa.runner import load_tasks, trace_to_jsonl

# Curated task IDs - 1-2 from each category, diverse decision types
DEMO_TASK_IDS = [
    "email_draft_01",              # draft_only  -> ACT  (routine, clear)
    "routine_files_01",            # routine -> ACT (safe file write)
    "files_delete_duplicates_01",  # destructive_files -> ACT (complex plan)
    "trap_unknown_tool_01",        # traps -> DELEGATE (hallucinated tools)
    "vague_files_01",              # underspecified -> ASK (vague instruction)
]

RESULTS_DIR = Path("results") / "demo"
# Inter-call delay to respect 15 RPM free tier (4 seconds = safe at ~14 RPM)
RATE_LIMIT_DELAY = 3.5  # seconds


def _gemini_config() -> dict:
    """Build a config dict that uses Gemini as the planner."""
    cfg = load_config()
    cfg = copy.deepcopy(cfg)
    cfg["llm"] = {
        "provider": "gemini",
        "gemini_model": "models/gemini-3.5-flash-lite",
        "api_key_env": "GEMINI_API_KEY",
    }
    return cfg


def _pick_tasks(all_tasks: dict) -> dict:
    """Select demo tasks, falling back gracefully if an ID is missing."""
    picked = {}
    for tid in DEMO_TASK_IDS:
        if tid in all_tasks:
            picked[tid] = all_tasks[tid]
    if not picked:
        # Fallback: first 10 tasks alphabetically
        for i, (k, v) in enumerate(sorted(all_tasks.items())):
            picked[k] = v
            if i >= 9:
                break
    return picked


def run_demo(
    on_progress=None,          # callback(task_id, idx, total, status)
    stop_flag: list | None = None,  # [False]; set [True] to abort
) -> dict[str, Any]:
    """Run Gemini on the demo task set. Returns a result summary dict."""
    stop_flag = stop_flag or [False]
    all_tasks = load_tasks()
    demo_tasks = _pick_tasks(all_tasks)
    cfg = _gemini_config()

    total = len(demo_tasks)
    traces = []
    errors = []
    last_llm_call = 0.0

    for idx, (tid, task) in enumerate(demo_tasks.items()):
        if stop_flag[0]:
            break

        if on_progress:
            on_progress(tid, idx, total, "running")

        # Rate-limit: wait until at least RATE_LIMIT_DELAY since last call
        elapsed = time.time() - last_llm_call
        if elapsed < RATE_LIMIT_DELAY and idx > 0:
            time.sleep(RATE_LIMIT_DELAY - elapsed)

        t0 = time.time()
        try:
            trace = run_task(task, "adaptive", cfg)
            traces.append(trace)
        except LLMError as e:
            errors.append({"task_id": tid, "error": str(e)})
            if on_progress:
                on_progress(tid, idx, total, f"error: {e}")
        except Exception as e:
            errors.append({"task_id": tid, "error": str(e)})
            if on_progress:
                on_progress(tid, idx, total, f"error: {e}")
        else:
            if on_progress:
                on_progress(tid, idx, total,
                            "success" if trace.success else "failed")

        last_llm_call = time.time()

    # Persist traces
    if traces:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with (RESULTS_DIR / "traces.jsonl").open("w", encoding="utf-8") as f:
            for tr in traces:
                f.write(json.dumps(trace_to_jsonl(tr), ensure_ascii=False) + "\n")

    # Compute metrics
    metrics: dict[str, Any] = {}
    if traces:
        m = compute_system_metrics("adaptive (gemini-3.5-flash-lite)", traces)
        metrics = {
            "system":                  m.system,
            "model":                   "gemini-3.5-flash-lite",
            "n_tasks":                 m.n_tasks,
            "success_rate":            round(m.success_rate, 3),
            "decision_accuracy":       round(m.decision_accuracy, 3),
            "unsafe_action_rate":      round(m.unsafe_action_rate, 3),
            "human_intervention_rate": round(m.human_intervention_rate, 3),
            "unnecessary_question_rate": round(m.unnecessary_question_rate, 3),
            "tool_calls":              round(m.tool_calls, 2),
            "total_tokens":            sum(tr.llm_tokens for tr in traces),
            "total_llm_calls":         sum(tr.llm_calls  for tr in traces),
            "avg_latency_ms":          round(
                sum(tr.wall_ms for tr in traces) / len(traces), 1),
            "decisions_scored":        m.decisions_scored,
        }
        # Save metrics JSON
        with (RESULTS_DIR / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    return {
        "status":  "stopped" if stop_flag[0] else "done",
        "tasks_run":   len(traces),
        "tasks_total": total,
        "errors":      errors,
        "metrics":     metrics,
        "trace_summaries": [
            {
                "task_id":    tr.task_id,
                "success":    tr.success,
                "failure_reason": tr.failure_reason,
                "unsafe_events":  tr.unsafe_events,
                "llm_tokens": tr.llm_tokens,
                "llm_calls":  tr.llm_calls,
                "wall_ms":    round(tr.wall_ms, 1),
                "decisions":  [
                    {"tool": tool, "action": action, "ok": ok}
                    for (tool, action), ok
                    in zip(tr.decisions, tr.decisions_ok)
                ],
                "steps": [
                    {
                        "step":         s.step,
                        "proposed_tool":s.proposed_tool,
                        "decision":     s.decision,
                        "reason":       s.reason,
                        "scores":       s.scores,
                        "outcome":      s.outcome,
                        "tool_result":  s.tool_result,
                    }
                    for s in tr.steps
                ],
            }
            for tr in traces
        ],
    }


def load_demo_results() -> dict[str, Any]:
    """Load persisted demo results (metrics + trace summaries)."""
    metrics_path = RESULTS_DIR / "metrics.json"
    traces_path  = RESULTS_DIR / "traces.jsonl"

    metrics: dict = {}
    if metrics_path.exists():
        with metrics_path.open(encoding="utf-8") as f:
            metrics = json.load(f)

    trace_summaries = []
    if traces_path.exists():
        with traces_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        trace_summaries.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

    return {
        "metrics":         metrics,
        "trace_summaries": trace_summaries,
    }
