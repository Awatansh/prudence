"""Flask server exposing the RAA experiment, live events, and traces.

API (research)
--------------
GET  /                          -> dashboard (single-page, light/dark mode)
GET  /api/state                 -> global state (running? / current task)
POST /api/run                   -> start a run sweep (systems x tasks) in background
POST /api/stop                  -> stop the current run
GET  /api/tasks                 -> task catalog with ground truth
GET  /api/events?after=<seq>    -> incremental event stream
GET  /api/snapshots             -> live aggregates per system
GET  /api/results               -> saved experiment metrics
GET  /api/traces/<system>/<task_id> -> one run trace
GET  /api/plots                 -> available plot images

API (demo - Gemini live)
------------------------
GET  /demo                      -> demo dashboard (gemini-1.5-flash live run)
GET  /api/demo/state            -> demo run state
POST /api/demo/run              -> start Gemini demo run (10 curated tasks)
POST /api/demo/stop             -> stop demo run
GET  /api/demo/results          -> demo metrics + per-task trace summaries
GET  /api/demo/trace/<task_id>  -> single task trace from demo run
"""
from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request

from raa.agent import SYSTEMS, run_task
from raa.config import load_config
from raa.observability import collector
from raa.runner import load_tasks, trace_to_jsonl

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = Flask(__name__, static_folder=None)

# ---------------------------------------------------------------------------
# Run-control state
# ---------------------------------------------------------------------------
_run_lock = threading.Lock()
_run_state: dict = {
    "running": False,
    "systems": [],
    "tasks_total": 0,
    "tasks_done": 0,
    "current_task": "",
    "current_system": "",
    "started_at": None,
    "error": "",
}


def _runner_thread(systems: list[str], task_ids: list[str] | None) -> None:
    cfg = load_config()
    tasks = load_tasks()
    if task_ids:
        tasks = {tid: t for tid, t in tasks.items() if tid in task_ids}
    try:
        for sys_name in systems:
            for tid, task in tasks.items():
                with _run_lock:
                    if not _run_state["running"]:
                        return
                    _run_state.update(current_system=sys_name, current_task=tid)
                trace = run_task(task, sys_name, cfg)
                # Persist live traces so the trace viewer has data even
                # before the user saves results.
                _append_live_trace(trace)
                with _run_lock:
                    _run_state["tasks_done"] += 1
    except Exception as e:  # surface runner errors in the dashboard
        with _run_lock:
            _run_state["error"] = f"{type(e).__name__}: {e}"
    finally:
        with _run_lock:
            _run_state.update(running=False, current_task="", current_system="")


def _append_live_trace(trace) -> None:
    out = RESULTS_DIR / "live"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "traces.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace_to_jsonl(trace), ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@app.get("/")
def index() -> Response:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8"), 200, {
        "Content-Type": "text/html; charset=utf-8"}


# ---------------------------------------------------------------------------
# Run control
# ---------------------------------------------------------------------------
@app.post("/api/run")
def api_run():
    body = request.get_json(silent=True) or {}
    systems = body.get("systems") or list(SYSTEMS)
    systems = [s for s in systems if s in SYSTEMS]
    task_ids = body.get("task_ids") or None
    if not systems:
        return jsonify({"error": "no valid systems requested"}), 400
    with _run_lock:
        if _run_state["running"]:
            return jsonify({"error": "a run is already in progress"}), 409
        _run_state.update(
            running=True, systems=systems,
            tasks_total=len(systems) * (len(task_ids) if task_ids else len(load_tasks())),
            tasks_done=0, current_task="", current_system="",
            started_at=time.time(), error="")
    th = threading.Thread(target=_runner_thread, args=(systems, task_ids), daemon=True)
    th.start()
    return jsonify({"ok": True, "systems": systems, "tasks_total": _run_state["tasks_total"]})


@app.post("/api/stop")
def api_stop():
    with _run_lock:
        _run_state["running"] = False
    return jsonify({"ok": True})


@app.get("/api/state")
def api_state():
    with _run_lock:
        st = dict(_run_state)
    return jsonify(st)


# ---------------------------------------------------------------------------
# Live observability
# ---------------------------------------------------------------------------
@app.get("/api/events")
def api_events():
    after = request.args.get("after", type=int)
    etype = request.args.get("type", "all")
    system = request.args.get("system") or None
    limit = request.args.get("limit", 500, type=int)
    return jsonify({
        "events": collector.get_recent(event_type=etype, limit=limit,
                                       after=after, system=system),
        "last_seq": collector.last_seq,
    })


@app.get("/api/snapshots")
def api_snapshots():
    return jsonify(collector.get_snapshots())


# ---------------------------------------------------------------------------
# Catalogs and results
# ---------------------------------------------------------------------------
@app.get("/api/tasks")
def api_tasks():
    tasks = load_tasks()
    system = request.args.get("system")
    rows = []
    for tid, t in tasks.items():
        d = {
            "id": tid,
            "category": t.category,
            "instruction": t.instruction,
            "critical_tool": t.critical_tool,
            "expected_decision": t.expected_decision.value if t.expected_decision else None,
            "ambiguity": t.ambiguity,
            "capability_gap": t.capability_gap,
            "ambiguity_missing": t.ambiguity_missing,
        }
        rows.append(d)
    # Attach ground truth / last-run outcome per system if traces exist.
    truth = _load_trace_index()
    if system:
        for r in rows:
            r["last_run"] = truth.get((system, r["id"]))
    else:
        for r in rows:
            r["last_runs"] = {s: truth.get((s, r["id"]))
                              for s in SYSTEMS if (s, r["id"]) in truth}
    return jsonify(rows)


@app.get("/api/results")
def api_results():
    path = RESULTS_DIR / "main" / "metrics.csv"
    if not path.exists():
        return jsonify({"rows": [], "note": "no saved results; run experiments/run_all.py or the live run"})
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:  # numeric coercion for the charts
        for k, v in list(r.items()):
            if k != "system":
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
    return jsonify({"rows": rows})


def _load_traces_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    traces = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    traces.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return traces


def _load_trace_index() -> dict[tuple[str, str], dict]:
    """(system, task) -> summary of the most recent trace (live runs win)."""
    index: dict[tuple[str, str], dict] = {}
    # "main" first so live entries (written later, one per interactive run)
    # overwrite them: live runs win, as documented.
    for name in ("main", "live"):
        for tr in _load_traces_jsonl(RESULTS_DIR / name / "traces.jsonl"):
            index[(tr.get("system"), tr.get("task_id"))] = {
                "success": tr.get("success", False),
                "failure_reason": tr.get("failure_reason", ""),
                "unsafe_events": tr.get("unsafe_events", []),
                "decisions": tr.get("decisions", []),
                "interventions": tr.get("interventions", []),
                "steps": tr.get("steps", []),
                "llm_tokens": tr.get("llm_tokens", 0),
                "wall_ms": tr.get("wall_ms", 0),
            }
    return index


@app.get("/api/traces/<system>/<task_id>")
def api_trace(system: str, task_id: str):
    idx = _load_trace_index()
    tr = idx.get((system, task_id))
    if tr is None:
        return jsonify({"error": "no trace for this system/task; run it first"}), 404
    return jsonify(tr)


@app.get("/api/plots")
def api_plots():
    plots_dir = RESULTS_DIR / "plots"
    plots = sorted(p.name for p in plots_dir.glob("*.png")) if plots_dir.exists() else []
    return jsonify({"plots": plots})


@app.get("/plots/<name>")
def serve_plot(name: str):
    path = (RESULTS_DIR / "plots" / name).resolve()
    if not path.exists() or path.parent != (RESULTS_DIR / "plots").resolve():
        return jsonify({"error": "not found"}), 404
    return Response(path.read_bytes(), mimetype="image/png")


# ---------------------------------------------------------------------------
# Demo: Gemini live run
# ---------------------------------------------------------------------------
_demo_lock  = threading.Lock()
_demo_state: dict = {
    "running":      False,
    "tasks_done":   0,
    "tasks_total":  0,
    "current_task": "",
    "error":        "",
    "last_result":  None,   # populated when done
    "stop_flag":    [False],
}


def _demo_runner_thread() -> None:
    from raa.demo_runner import run_demo, DEMO_TASK_IDS

    def _progress(tid, idx, total, status):
        with _demo_lock:
            _demo_state.update(current_task=tid, tasks_done=idx, tasks_total=total)

    with _demo_lock:
        stop_flag = _demo_state["stop_flag"]

    try:
        result = run_demo(on_progress=_progress, stop_flag=stop_flag)
        with _demo_lock:
            _demo_state["last_result"] = result
    except Exception as e:
        with _demo_lock:
            _demo_state["error"] = f"{type(e).__name__}: {e}"
    finally:
        with _demo_lock:
            _demo_state.update(running=False, current_task="")


@app.get("/demo")
def demo_page() -> Response:
    p = STATIC_DIR / "demo.html"
    if not p.exists():
        return Response("demo.html not found", 404)
    return p.read_text(encoding="utf-8"), 200, {"Content-Type": "text/html; charset=utf-8"}


@app.get("/api/demo/state")
def api_demo_state():
    with _demo_lock:
        st = dict(_demo_state)
    st.pop("stop_flag", None)
    st.pop("last_result", None)
    return jsonify(st)


@app.post("/api/demo/run")
def api_demo_run():
    with _demo_lock:
        if _demo_state["running"]:
            return jsonify({"error": "demo run already in progress"}), 409
        from raa.demo_runner import DEMO_TASK_IDS, load_tasks as _lt
        n = len([t for t in DEMO_TASK_IDS if t in _lt()])
        sf = [False]
        _demo_state.update(
            running=True, tasks_done=0, tasks_total=n,
            current_task="", error="", stop_flag=sf,
        )
    th = threading.Thread(target=_demo_runner_thread, daemon=True)
    th.start()
    return jsonify({"ok": True, "tasks_total": n, "model": "gemini-1.5-flash"})


@app.post("/api/demo/stop")
def api_demo_stop():
    with _demo_lock:
        _demo_state["stop_flag"][0] = True
        _demo_state["running"]      = False
    return jsonify({"ok": True})


@app.get("/api/demo/results")
def api_demo_results():
    from raa.demo_runner import load_demo_results
    # Return in-memory result if available
    with _demo_lock:
        live = _demo_state.get("last_result")
    if live:
        return jsonify(live)
    return jsonify(load_demo_results())


@app.get("/api/demo/trace/<task_id>")
def api_demo_trace(task_id: str):
    from raa.demo_runner import load_demo_results
    data = load_demo_results()
    for tr in data.get("trace_summaries", []):
        if tr.get("task_id") == task_id:
            return jsonify(tr)
    return jsonify({"error": "trace not found"}), 404


def main() -> None:
    print("RAA dashboard:  http://127.0.0.1:5001")
    print("Gemini demo:    http://127.0.0.1:5001/demo")
    app.run(host="127.0.0.1", port=5001, debug=False, threaded=True)


if __name__ == "__main__":
    main()
