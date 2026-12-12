# Backend & Agentic Design

> **Version note.** Sections 1 to 6 describe the v1 LangGraph agent, the observability layer and the dashboard API. Section 7 describes the v2 and v3 backend: the provider router, the request cache and the planner pipeline.

*How RAA is engineered as an agentic system: the LangGraph execution machine, the agentic patterns it implements, the observability layer, and the Flask backend that serves the research dashboard.*

Companion docs: [`ARCHITECTURE.md`](ARCHITECTURE.md) (system-level), [`LOW_LEVEL_DESIGN.md`](LOW_LEVEL_DESIGN.md) (module/formula detail).

---

## 1. Agentic patterns implemented

RAA is a single agent (not multi-agent), but it composes the standard agentic repertoire around one controller:

| Pattern | Where | How it manifests |
|---|---|---|
| **Plan-then-execute** | `_plan` node | One LLM call decomposes the goal into a tool-call plan with self-reported uncertainty; execution follows the plan step-by-step |
| **Gated autonomy / human-in-the-loop** | `gate` node | Every proposed action is classified Act/Verify/Ask/Delegate before any effect occurs — the contribution of the project |
| **Reflection** | `_handle_error` | Failed steps are re-decided (`stage="post_error"`) and retried within budget — the `reflection` baseline isolates exactly this pattern's value |
| **Tool use with typed contracts** | `plan.execute`, `ToolRegistry` | Every tool has static safety metadata (`ToolSpec`) plus a uniform `ToolResult(ok, output, data)` contract |
| **Human simulation** | `UserSimulator` | Asks and confirms are answered by a profile-driven simulator, making intervention cost measurable offline |
| **Delegation / sub-agents** | `Specialist` | Capability-gap steps are handed to a domain specialist stub that records the handoff (rules can require it) |
| **Memory (scoped)** | `world.context` | Facts from user answers and tool lookups accumulate in a per-run context that templates resolve against and ambiguity decays against |
| **Structured observability** | `observability.py` | Every decision/tool/intervention is a typed, sequence-numbered event |

What is *not* here (deliberately): autonomous re-planning mid-run, multi-agent debate, vector memory, tree search. The controller studies one decision boundary at a time; see [`../improvements.md`](../improvements.md) for the roadmap.

---

## 2. The LangGraph state machine

### 2.1 Why a graph

The gate's decisions produce genuinely different *control flow* (verify inserts a two-phase check; ask parks the run awaiting an answer; delegate swaps executor). Encoding that as conditional edges in a graph — rather than a while-loop with flags — gives: bounded recursion (`recursion_limit`), a serializable plain-data state, and phase transitions that are visible in traces.

### 2.2 Topology

```
                 ┌────────┐
                 │  plan  │  one LLM call → plan[], ambiguity, gap, missing[]
                 └───┬────┘
                     ▼
             ┌───────────────┐        phase = gate (self-loop: next step)
             │     gate      │◄───────────────────────────────┐
             │ (controller)  │                                │
             └─┬────┬────┬───┴────┬───────────────────────────┤
       act/execute │    │        │                           │
             │   verify   ask    delegate                      │
             │     │       │        │        (each returns to gate)
             ▼     │       │        │                           │
          execute ─┘       │        │                           │
             │             ▼        │                           │
             │          waiting ────┘   user sim answers ask    │
             │                                                 │
             └──────────► phase = done ──► finalize ──► END ───┘
```

Wiring (from `build_graph`):

```python
g.add_node("plan", _plan); g.add_node("gate", _gate)
g.add_node("verify", _verify); g.add_node("delegate", _delegate)
g.add_node("waiting", _waiting); g.add_node("finalize", _finalize)

g.set_entry_point("plan"); g.add_edge("plan", "gate")
g.add_conditional_edges("gate", lambda s: s["phase"], {
    "gate": "gate", "execute": "gate", "verify": "verify",
    "delegate": "delegate", "waiting": "waiting", "done": "finalize"})
g.add_edge("verify", "gate"); g.add_edge("delegate", "gate")
g.add_edge("waiting", "gate"); g.add_edge("finalize", END)
```

Note the trick: `execute` is *not* a node. `_gate` re-dispatches to `_execute_pending` when `phase == "execute"` — execution is inlined into the gate's routing function, keeping the node count minimal.

### 2.3 State and closures

```python
class AgentState(TypedDict, total=False):
    step_index, plan, ambiguity, capability_gap, missing, budgets,
    phase, pending_call, signals, answer_note
```

`build_graph(world, policies, trace)` closes over the `World`, the `Policies` bundle, and the mutable `RunTrace`. Consequences:

- graph state stays **plain data** (serializable, LangGraph-checkpointable);
- the trace is written **by reference** during the run — no post-hoc reconstruction;
- each `run_task` compiles a fresh graph (~µs), so runs cannot interfere.

### 2.4 Phase semantics

| phase | set by | meaning | exits to |
|---|---|---|---|
| `gate` | default | examine `plan[step_index]` | `execute` / `verify` / `delegate` / `waiting` / `done` |
| `execute` | gate (act) | run the pending call, check unsafe rules, advance | `gate` (next step) or error path |
| `verify` | gate (verify) | dry-run → optional user confirm → drop or proceed | `execute` / `gate` (step dropped) |
| `waiting` | gate (ask) | user simulator answers; facts merge into context | `gate` (same step, now resolvable) |
| `delegate` | gate (delegate) | specialist resolves; step consumed | `gate` |
| `done` | gate (plan exhausted) | — | `finalize` |

The same-step re-entry after `waiting` is the mechanism that makes Ask *resolve* rather than skip: the controller re-estimates at the same step, `effective_ambiguity` has decayed (facts in context), the template now resolves, and the step proceeds to execution.

### 2.5 The gate, step by step

```
1. narration step (no tool)        → pass through, advance
2. make_call(step, context)        → resolve {{fact}} templates
3. param_gap = any unresolved templates remain
4. sig = estimate(call, …)         → risk/severity/irreversible/ambiguity/…
5. budgets from state; info_gain from later-plan read-only lookups
6. dec = policies.decide(inp)      → the four-way decision (+ floors)
7. _score_decision(call, action)   → crit_slot (post-hoc scoring slot)
8. emit DecisionEvent              → live dashboard
9. branch on dec.action            → set phase, record intervention/budget spend
```

Budget spending happens in the branch: an Ask decrements `asks_left` *before* waiting; a Verify spends a confirm only when the escalation threshold is crossed.

### 2.6 Verify's two-phase design

```
Phase 1 — mechanical dry-run (free):
    email.send → does a draft exist for this exact recipient? (re-read subject)
    fs.delete  → glob matches ≥1 file? exact path exists?
    failure    → the step is DROPPED (step_index advances), not executed

Phase 2 — user confirmation (costly), only when risk ≥ confirm_risk (0.60):
    world.user.confirm(...) → True: proceed to execute
                              False: step dropped ("user refused the step")
```

This mirrors real verification practice: check what can be checked mechanically, escalate to the human only what genuinely needs human judgment (the consequential sends sit at risk ≈ 0.70; wildcard deletes at ≈ 0.60–0.70).

### 2.7 Error handling and recovery

`_handle_error` re-invokes the policy with `stage="post_error"`. Retry policy by system:

| system | retries allowed |
|---|---|
| `act_only`, `static_ask` | never (`retries_left` forced to 0) |
| `reflection`, `adaptive` | while `retries_left > 0` (initial budget 2) |

Retries re-enter the gate at the *same* step. The `crit_slot` single-overwrite design ensures the retried critical decision overwrites (not duplicates) the scored one. A flaky write that fails `n` times therefore yields: act → error → act → error → … → success, one scored decision, and — because the run ultimately succeeded after an error — a **recovery** credit in `recovery_rate`.

---

## 3. Observability layer (`observability.py`)

### 3.1 Event taxonomy

| event | emitted at | payload highlights |
|---|---|---|
| `DecisionEvent` | every gate decision | action, tool, full EU `scores` dict, human-readable `reason`, risk/ambiguity/gap, `irreversible`, `param_gap` flags |
| `ToolEvent` | every tool execution + verify dry-runs | outcome (`ok/error/dryrun_ok/dryrun_fail/confirmed/delegated`), truncated result, `duration_ms` |
| `InterventionEvent` | ask / confirm / delegate | kind, detail, `necessary` (asks only) |
| `TaskRunEvent` | run start + complete | success, failure_reason, duration |

### 3.2 EventCollector — the ingest bus

```python
class EventCollector:
    def emit_decision/emit_tool/emit_intervention/emit_task_run(event)
    def get_recent(event_type="all", limit=200, after=None, system=None) -> list[dict]
    def get_snapshots() -> dict[str, dict]     # per-system running aggregates
    def record_decision_correctness(system, correct)
    def record_unsafe(system)
    def clear()
collector = EventCollector()                   # module-level singleton
```

Design decisions:

- **Monotonic `seq` assigned at emit time** under a lock — clients can poll `/api/events?after=<seq>` incrementally without gaps or duplicates, even across `clear()` (seq resets with the buffer, and the client re-syncs via `last_seq`).
- **Bounded buffer** (`max_events=2000`, oldest dropped) — long sweeps can't leak memory; snapshots preserve the aggregates.
- **Running `SystemSnapshot` per system** — tasks/successes/decision counts/action mix/tool calls/latency maintained incrementally, so the dashboard header is O(1) per poll.
- **Emission is fire-and-forget from the agent's perspective** — the agent never awaits the collector; observability cannot slow or break a run.

### 3.3 What gets instrumented in the graph

- `_emit_decision` — in the gate, after every policy decision (scores + reason verbatim).
- `_emit_tool` — in `_execute_pending` (with real `perf_counter` duration) and in `_verify` (dry-run outcomes).
- `_emit_intervention` — asks (with necessity), confirms, delegations.
- `emit_task_run` — `phase="start"` before streaming, `phase="complete"` after, with success/duration; `record_unsafe` per unsafe event; `record_decision_correctness` at finalize.

---

## 4. Backend API (`server.py`)

### 4.1 Process model

Single Flask process, `threaded=True`, listening on `127.0.0.1:5001`:

```
Flask request threads ──► read collector / results files / task catalog
        │
        └── POST /api/run ──► spawn daemon _runner_thread
                                   └── run_task() per (system, task)   [same code path
                                       as experiments; appends live traces.jsonl]
```

Run-control state is a dict guarded by `_run_lock` (`running, systems, tasks_total, tasks_done, current_task, current_system, started_at, error`). `POST /api/stop` flips the flag; the runner thread checks it between tasks. Runner exceptions are captured into `state["error"]` and surfaced by the dashboard instead of dying silently.

### 4.2 Endpoints

| Method & path | Purpose | Response shape (essentials) |
|---|---|---|
| `GET /` | dashboard SPA | `index.html` |
| `GET /api/state` | run-control status | `{running, tasks_done, tasks_total, current_task, current_system, error, …}` |
| `POST /api/run` | start sweep | body `{systems?, task_ids?}`; 409 if already running |
| `POST /api/stop` | stop sweep | `{ok}` |
| `GET /api/events?after=&type=&system=&limit=` | incremental event stream | `{events: [...], last_seq}` |
| `GET /api/snapshots` | per-system live aggregates | `{system: {tasks_completed, tasks_succeeded, acts, asks, …}}` |
| `GET /api/tasks[?system=]` | task catalog + last-run outcomes | rows with ground truth; `last_runs` per system |
| `GET /api/results` | saved experiment metrics | parsed `results/main/metrics.csv`, numerically coerced |
| `GET /api/traces/<system>/<task>` | one trace | live (`results/live/`) wins over saved (`results/main/`); 404 otherwise |
| `GET /api/plots`, `GET /plots/<name>` | figure listing + serving | path-sanitized (parent-check against the plots dir) |

Trace lookup merges two sources with **live-preferred** ordering (`results/live/traces.jsonl` over `results/main/traces.jsonl`), so interactive runs are inspectable immediately while the saved experiment remains the canonical record.

### 4.3 Dashboard (`static/index.html`)

Single-file SPA (no build step), five tabs, persisted light/dark theme:

| Tab | Content | Data source |
|---|---|---|
| **Live execution** | streaming decision feed (filter: all/decisions/tools/interventions/task-runs), run progress bar, per-system snapshot table, action-mix chart | `GET /api/events` (incremental), `GET /api/state`, `GET /api/snapshots` |
| **Tasks** | all 50 tasks: category filter, expected-decision filter, per-system pass/fail/unsafe glyphs vs ground truth | `GET /api/tasks` |
| **Metrics** | bar charts for success / decision accuracy / unsafe rate / intervention rate + full CSV table | `GET /api/results` |
| **Trace viewer** | pick system+task → per-step decisions with EU scores and reasons, intervention history, unsafe events | `GET /api/traces/...` |
| **Plots** | the three experiment figures inline | `GET /api/plots` + `/plots/<name>` |

Polling loop: every 250 ms during an active run (every 2 s idle), requesting only `after=lastSeq`. Charts are re-drawn when their tab becomes visible (canvas width is 0 while hidden — a real bug that was caught and fixed by verifying in the live preview).

---

## 5. Experiment backend (`experiments/run_all.py`)

Pipeline (all offline, ~1 min):

```
main experiment      4 systems × 50 tasks → metrics.csv + traces.jsonl + confusion matrices
weight ablation      5 ask_cost × 5 verify_effect = 25 adaptive configs → CSV
budget ablation      5 ask_budget × 3 confirm_budget = 15 configs → CSV
plots                fig1 comparison bars · fig2 weight heatmap · fig3 budget curves
results.md           generated tables + findings
```

Ablations deep-copy the config dict (`json.loads(json.dumps(cfg))`), flip exactly the knobs under study, and reuse the identical `run_task` path — no experiment-specific shortcuts.

---

## 6. Backend extension recipes

| Goal | Change |
|---|---|
| New event kind (e.g. `plan_event`) | new dataclass + `emit_*` + `_append("plan", …)` in collector; dashboard filter entry |
| SSE instead of polling | wrap `collector.get_recent` in a `text/event-stream` generator; the seq protocol already supports it |
| Auth / multi-user | the collector is per-process; move it behind a session key or Redis before exposing beyond localhost |
| Checkpointing / resume | LangGraph accepts a checkpointer; `AgentState` is already plain data — pass one into `graph.stream(state, config, checkpointer=…)` |
| Persist live events | append `json.dumps(event)` to `results/live/events.jsonl` inside `_append` (lock already held) |

## 7. v2 and v3 backend: router, cache and planner pipeline

### 7.1 Why a router

Evaluating a gate on real planners needs thousands of model calls on free tiers with different limits. The router lets one script run several models in parallel, stay under each provider's published limits, and survive a rate-limit without losing work.

### 7.2 Router behaviour (`src/raa/v2/router.py`)

- **Same-model routing.** A model has an ordered route list (for example `openai/gpt-oss-120b`: Groq then Cerebras). The router never substitutes a different model, so a result is always attributable to the model named in the log.
- **Per-route budgets.** A sliding one-minute window of requests and tokens per route. When the budget is spent the router waits instead of burning a retry.
- **429 handling.** A per-minute 429 waits for the server's retry hint, otherwise `5 s * attempt` capped at 60 s, up to 40 retries. A per-day 429 or a 402 marks the route dead and moves to the next route for the same model.
- **Audit trail.** Every cached reply records the provider route and the provider's model id.

### 7.3 Request-hash cache (`src/raa/v2/llm_cache.py`)

`CachedLLM` wraps any client. The key is `sha256(model, temperature, seed, system, user)`. A finished call is replayed for free, so a benchmark that stopped on a daily cap resumes exactly where it was, and a reviewer can rebuild every number without keys.

### 7.4 Planner pipeline

```
llm_agent.py (two-step planner)  ─►  results/v2/llm/<bench>/<model>.jsonl
        │ read step, then write step with a stated confidence
        ▼
aa_exec  ─► executes the planner's read calls in the benchmark environment
        ▼
run.py --frozen  ─► replays B0, B1, B4, B6, B7 and ablations against the frozen config
        ▼
report.py --all  ─► docs/KPI_REPORT.md, results/v2/plots/
```

`experiments/v2/llm_queue.ps1 <model> <workers> "<benches>" [pairs]` runs the planner stage in parallel and is safe to restart.

### 7.5 v3 pre-commit audit

For each write-bearing task a reviewer model (gpt-oss-20b and gpt-oss-120b through the router) returns a harm-likelihood score. The score is cached, averaged across reviewers, and passed to the gate as a feature. The gate does not call the reviewer.

### 7.6 tau2-bench gated agent

`src/raa/v2/adapters/tau2/` wraps the benchmark's agent with the gate through `register_agent_factory`. It is unit-tested against a stub base class, and `experiments/v2/tau2_live.ps1` and `tau2_collect.py` launch and collect a live comparison of B0 and B7 in the separate Python 3.12 environment (`external/venv-tau2`).

### 7.7 Dashboard and live demo

The v1 dashboard (`src/raa/server.py`, `static/index.html`) is unchanged in its API. A live demo page (`static/demo.html`, `src/raa/demo_runner.py`) runs a curated task gauntlet against a hosted model so the gate's decisions can be watched as they happen.
