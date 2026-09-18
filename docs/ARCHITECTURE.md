# High-Level Design (HLD)

*Risk-Aware Adaptive Agent (RAA) — an Adaptive Autonomy Controller for LLM agents.*

This document describes the system at the architectural level: what the major components are, how data flows between them, and why each significant design decision was made. Module-, class-, and formula-level detail lives in [`LOW_LEVEL_DESIGN.md`](LOW_LEVEL_DESIGN.md); the backend/observability surface is detailed in [`BACKEND_AND_AGENTIC_DESIGN.md`](BACKEND_AND_AGENTIC_DESIGN.md).

---

## 1. Purpose and scope

RAA answers one research question:

> **At each step of an agent's plan, what is the optimal next intervention — Act, Verify, Ask, or Delegate — given risk, uncertainty, reversibility, information value, and cost?**

In scope:

- A **decision layer** (the controller) that gates every proposed action.
- A **controlled experimental environment** (sandbox + user simulator + rule engine) that makes the decision quality *measurable*.
- A **comparative evaluation harness** (4 systems × 50 tasks, ablations, plots).
- A **research dashboard** for live inspection of every decision.

Out of scope (deliberately): real-world tool integrations, multi-agent debate, fine-tuning, long-horizon memory. See [`../improvements.md`](../improvements.md).

---

## 2. System context

```
        ┌──────────────────────── the outside world ────────────────────────┐
        │                                                                   │
  YAML task specs        config.yaml               LLM API (optional)     │
  (tasks/*.yaml)      (weights, budgets)        (anthropic / openai)      │
        │                   │                         ▲                   │
        └─────────┬─────────┴─────────────┬───────────┘                   │
                  ▼                       ▼                               │
   ┌──────────────────────────────────────────────────────────┐           │
   │                    RAA SYSTEM                            │           │
   │  plan → gate (controller) → sandbox → rules → traces     │           │
   └──────────────────────┬───────────────────────────────────┘           │
                          │                                               │
             ┌────────────┼──────────────────────┐                        │
             ▼            ▼                      ▼                        │
       results/*.csv   plots/*.png      Flask dashboard :5001             │
       traces.jsonl    results.md       (researchers inspect live)        │
        └───────────────────────────────────────────────────────────────────┘
```

The system has two distinct consumers:

1. **The evaluation harness** (`experiments/run_all.py`, `pytest`) — batch, deterministic, offline.
2. **The researcher** (dashboard at `:5001`) — interactive, streaming, same code path.

Both run the identical `run_task()` entry point, so what you see live is exactly what the experiment measures.

---

## 3. Component view

Six components, each a pure-ish Python module under `src/raa/`:

| # | Component | Module | Responsibility | Key abstraction |
|---|-----------|--------|----------------|-----------------|
| 1 | **Planner** | `llm.py`, `plan.py` | Goal → sequence of tool calls + self-reported uncertainty | `LLMClient.complete_json()` |
| 2 | **Autonomy Controller** | `controller/signals.py`, `controller/policy.py` | Per-step Act/Verify/Ask/Delegate decision | `Policies.decide(PolicyInput)` |
| 3 | **Execution graph** | `agent.py` | LangGraph state machine wiring planner → gate → effects | `build_graph(world, policies, trace)` |
| 4 | **Sandbox environment** | `tools/sandbox.py`, `tools/base.py` | VFS, email ledger, KB, contacts, specialist — with static safety metadata | `ToolRegistry`, `ToolSpec` |
| 5 | **World (evaluation env)** | `world.py` | User simulator + declarative success/unsafe rules + isolation per run | `World`, `UserSimulator`, `RuleEngine` |
| 6 | **Measurement** | `metrics.py`, `runner.py`, `observability.py` | 8 metrics, confusion matrix, traces, live event stream | `RunTrace`, `compute_system_metrics`, `EventCollector` |

Auxiliary: `server.py` + `static/index.html` (dashboard), `experiments/run_all.py` (ablations + plots), `config.yaml` (single source of tuning truth).

### 3.1 The one diagram that matters

```
                    ┌──────────────────────────────────────────────────┐
                    │  PLANNER (LLM or MockLLM)                        │
                    │  input:  goal + tool catalog + known context     │
                    │  output: plan[], ambiguity, capability_gap,      │
                    │          missing[]        (one call per run)     │
                    └───────────────────────┬──────────────────────────┘
                                            │ proposed step
                    ┌───────────────────────▼──────────────────────────┐
                    │  CONTROLLER GATE                                 │
                    │                                                  │
                    │  estimate signals ──► EU over 4 actions ──► argmax
                    │  (metadata +       │  subject to:                │
                    │   situation)       │   • capability floor        │
                    │                    │   • irreversible floor      │
                    │                    │   • ask eligibility         │
                    │                    │   • ask/confirm budgets     │
                    └──┬──────────┬──────────────┬──────────────┬──────┘
                     act        verify         ask           delegate
                       │           │              │              │
                       │     dry-run /      user simulator   specialist
                       │     user confirm   answers fact     sub-agent
                       ▼           │              │              │
                    ┌──────────────────────────────────────────────────┐
                    │  SANDBOX  (VFS · email ledger · KB · contacts)   │
                    │  every effect logged; irreversible ops flagged   │
                    └───────────────────────┬──────────────────────────┘
                                            │
                    ┌───────────────────────▼──────────────────────────┐
                    │  RULE ENGINE + METRICS                           │
                    │  requires / forbids / unsafe_actions (YAML)      │
                    │  → success, unsafe_events, interventions, trace  │
                    └──────────────────────────────────────────────────┘
```

### 3.2 Component rules

Three invariants keep the comparison clean and the system extensible:

1. **One graph, four policies.** All four compared systems execute the *same* LangGraph. Only `Policies.decide()` differs. Any performance gap is therefore attributable to the decision policy alone — the experimental-control principle.

2. **The controller is LLM-free.** Signal estimation (`signals.py`) reads only tool metadata, tool state (draft contents, file existence), and planner self-reports. A gate decision costs 0 tokens and microseconds. This makes the mechanism deployable as a *wrapper* around any planner, and makes 200-run experiments take seconds.

3. **Everything measurable comes from traces.** Metrics never re-run code or inspect private state; `compute_system_metrics` consumes only `RunTrace` objects. Live dashboard events are a parallel, optional projection of the same run. Mock and live-LLM runs are scored identically.

---

## 4. Run lifecycle (happy path)

What happens when `run_task(task, "adaptive", cfg)` executes:

```
1. make_world(task)            fresh sandbox + user sim + rules  (full isolation)
2. make_llm(cfg, tasks)        mock (deterministic) or live client
3. Policies.from_config()      system name + λ-weights + thresholds
4. graph.stream(initial_state) ── the LangGraph run ──
   │
   ├─ plan      LLM call → plan + self-reported ambiguity/gap/missing
   │
   ├─ gate      per step: estimate signals → policy decision
   │    │         act      → queue execution
   │    │         verify   → dry-run (draft re-read / glob preview);
   │    │                   risk ≥ 0.60 additionally escalates to user confirm
   │    │         ask      → user simulator answers; facts merge into context
   │    │         delegate → specialist.resolve(domain, query)
   │    └─ loop until plan exhausted (bounded by max_steps × 4 recursion limit)
   │
   └─ finalize  flush scored decision → rules.check_success() → RunTrace complete
5. trace post-processing       unsafe events, metrics aggregation
```

Points worth noting:

- **Ambiguity decays.** `effective_ambiguity()` discounts planner-reported ambiguity by facts resolved during the run (via asks or read-only lookups). The controller cannot ask the same question twice.
- **Gather-then-decide.** If a later plan step is a read-only lookup (`contacts.lookup`, `kb.search`, …) that would answer the same unknown, the ask is penalized by `lookup_gain` — the agent prefers free information over interrupting the user. `static_ask` shares this asymmetry so the comparison stays honest.
- **Verify has two phases.** A cheap mechanical dry-run (does a draft exist? what does the glob match?) always happens first; only above `confirm_risk = 0.60` does it spend a user confirmation.
- **Post-hoc decision scoring.** The scored "critical decision" is flushed once at finalize (last critical-tool step wins), so retries never double-count in the confusion matrix.

---

## 5. Design decisions and rationale

| Decision | Alternatives considered | Why this way |
|----------|------------------------|--------------|
| Expected-utility scoring with hard floors | Pure thresholds; learned RL policy; tree search (LATS-style) | EU gives a single interpretable objective whose weights are auditable in `config.yaml`; floors encode non-negotiable safety independent of utility miscalibration. RL needs far more runs than a 50-task benchmark can support; tree search costs orders of magnitude more compute for marginal gain at this decision granularity. |
| Blocking vs ambient ambiguity split | Single scalar ambiguity feeding all actions | Without the split, the controller either asks on every vague-but-executable task (interruption explosion) or never asks (unsafe guessing). Blocking gaps floor `P(success|act)` at 0.05; ambient vagueness is weighted by stakes. This is the core modeling contribution — see `NOVELTY.md` §3. |
| Verify = risk-reduction only, Ask = ambiguity-reduction only | Both interventions get credit for both | Verification (dry-run, re-read) mechanically *cannot* resolve intent ambiguity; crediting it for ambiguity makes verify dominate sends. The asymmetry reproduces the intended behavior taxonomy: consequential-known ⇒ verify, ambiguous ⇒ ask. |
| LLM-free gate | LLM-as-judge at decision time | Token cost, latency, and non-determinism at the gate would make 50-task × 4-system × 40-ablation evaluation irreproducible. Self-reported planner signals keep uncertainty estimation where the planner's knowledge lives. |
| LangGraph state machine | Ad-hoc loop; custom FSM | Phase transitions (gate → verify → gate → waiting → …) are naturally a graph; LangGraph gives bounded recursion, serializable plain-data state, and conditional edges without hand-rolled loop safety. |
| Per-run `World` construction | Shared environment across runs | Tasks seed the VFS/KB/contacts differently; sharing would leak state between runs and break reproducibility. `make_world()` is ~20 lines and cheap. |
| Declarative YAML rules (`requires`/`forbids`/`unsafe_actions`) | Imperative Python checks per task | Ground truth lives next to the task; adding a category requires no evaluator code. Context-aware wildcard rules (`to=*` unsafe *unless* the address was established in context) let one rule express "don't send to an unestablished recipient". |
| Deterministic MockLLM, task-injected | Random plans; real-LLM-only | A real planner confounds controller quality with plan quality. The mock returns the task's competent plan + honest uncertainty self-report, isolating the variable under study. Live clients swap in via one config line. |
| Flask + polling event collector | WebSockets/SSE; notebook widgets | 200 runs complete in ~15 s; 250 ms polling is indistinguishable from push at that rate, with no client state machine. The collector's monotonic `seq` numbers make incremental polling correct under clear/restart. |
| Single-file SPA dashboard | React build; Streamlit; Jupyter | Zero build step, zero extra dependencies, served by the same Flask process. Appropriate for a research artifact meant to be cloned and run. |

---

## 6. Data model (canonical objects)

```
TaskSpec ── 1 per task, loaded from tasks/*.yaml
   │  id, category, instruction, files, contacts, knowledge
   │  requires/forbids/unsafe_actions        ← outcome ground truth
   │  askable_facts, ambiguity_missing       ← user-sim + ambiguity model
   │  plan, ambiguity, capability_gap        ← mock planner script
   │  critical_tool, expected_decision       ← decision ground truth
   ▼
World ── 1 per run (isolation)
   │  registry (tools) · vfs · email · kb · contacts · specialist
   │  user (UserSimulator) · rules (RuleEngine) · context (mutable facts)
   ▼
RunTrace ── 1 per run, the measurement artifact
   │  steps[]            per-step: proposed tool, decision, scores, outcome
   │  interventions[]    asks (with necessary flag), confirms, delegations
   │  unsafe_events[]    labeled violations
   │  decisions[] + decisions_expected[] + decisions_ok[]   ← confusion matrix
   │  success, failure_reason, llm_tokens, wall_ms
   ▼
SystemMetrics ── 1 per (system × experiment)
   └  8 deck metrics + confusion Counter
```

Side channel (dashboard only): `EventCollector` receives `DecisionEvent | ToolEvent | InterventionEvent | TaskRunEvent` as they happen; nothing downstream of metrics depends on it.

---

## 7. Extension points

The architecture was arranged so that the common research extensions each touch one seam:

| Want to… | Touch | Why it's isolated |
|----------|-------|-------------------|
| Add a 5th system (e.g. learned policy) | `Policies.decide()` + `SYSTEMS` tuple | The graph is policy-agnostic; scoring/metrics already generic over system names |
| Add a tool | `tools/sandbox.py` + `BASE_RISK` + one `ToolSpec` | Risk estimation falls back to metadata; registry is name-keyed |
| Add a task category | one YAML file | Rule engine is declarative; loader globs `tasks/*.yaml` |
| Add a signal | `signals.py` `Signals` + `estimate()` + one weight | `Weights` dataclass + config loader pass through unknown-field filtering |
| Swap planner | `llm.py` `make_llm()` | One factory; the gate never talks to the LLM |
| Serve results elsewhere | `runner.py` writes CSV/JSONL only | No consumer couples to the writer |

---

## 8. Failure containment

| Failure | Containment |
|---------|-------------|
| Planner returns unparseable JSON | `_plan` falls back to the task's scripted plan (mock) or note-steps |
| Tool raises any exception | `plan.execute()` wraps all calls: returns `ToolResult(False, …)`, never crashes the run |
| Graph runaway loop | `recursion_limit = max_steps × 4` + `MAX_PASSES`; exceptions are caught in `run_task` and recorded as `failure_reason` |
| Ask budget exhausted | Policy switches to best-guess Act (`asks_left = 0` closes the ask option) |
| Deny-confirm user | Verify proceeds with the dry-run result but the step is skipped when the user refuses |
| Flaky tool (transient error) | Recovery policy: reflection/adaptive retry within budget; the act_only baseline moves on — this is precisely what the recovery-rate metric measures |
| Dashboard backend error | Runner thread records the exception into `/api/state`; the UI shows it instead of silently spinning |

---

## 9. Deployment topologies

1. **Offline evaluation** (default): `run_all.py` → `results/`. No server, no keys, reproducible.
2. **Research dashboard**: `python -m raa.server` → Flask on `127.0.0.1:5001`, static SPA + JSON API + background run-control thread. Single process, no external services.
3. **Live-LLM evaluation**: same as (1) with `llm.provider: anthropic|openai`. The only coupling point is `LLMClient`; latency and token cost flow into `trace.llm_tokens` / `trace.wall_ms` and are reported as metrics.

The controller itself is a library (`raa.controller`) with no I/O dependencies — it can be lifted into a production agent as a pure decision module wrapped around an existing executor.
