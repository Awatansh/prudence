# High-Level Design (HLD)

> **Version note.** Sections 1 to 9 describe the v1 four-way controller. Section 10 describes the v2 and v3 gate, the evaluation stack around it, and how the same design is used as an adapter over any planner model.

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

## 10. v2 and v3: the gate as an adapter over any model

### 10.1 What changed in one paragraph

v1 chose among four interventions using signals the planner reported about itself. v2 replaces that with a **pure-Python gate** that reads only observable state (the proposed call, its arguments, tool flags, and which arguments came from the user or from tool output), chooses among **seven actions** from one declared cost table, and bounds its unsafe-execution rate with conformal risk control. v3 adds an optional **pre-commit audit** that runs outside the gate and reaches it as a number. The gate itself makes no LLM call and no network connection, and its p95 latency is 0.017 ms.

### 10.2 Component view

```
 user goal ──► Planner (any LLM, served through the provider router + request cache)
                  │ proposed tool call
                  ▼
        ┌──────────────────────────────────────────────┐        offline, once per model
        │ GATE  (src/raa/v2/gate.py, pure Python)      │◄───── calibrate.py: lambda, tau, kappa
        │  features → estimator → expected-loss rule   │       (CRC + LTT on a calibration split)
        │  → risk veto → fail-closed wrapper           │
        └──┬──────┬───────┬────────┬────────┬────────┬────────┐
          ACT   LOOKUP   CHECK   ASK_INFO  CONFIRM  ESCALATE  STOP
                  │                         ▲
                  │ optional signal         │ harm-likelihood score
                  └──────► Pre-commit audit (reviewer LLM, outside the gate)
        Benchmark adapters ──► replay the decisions with each benchmark's own scorer
        report.py ──► tables, plots, docs/KPI_REPORT.md from committed logs
```

### 10.3 Components

| Component | File | Role |
|---|---|---|
| Decision rule | `src/raa/v2/policy.py` | `Costs`, `resolve_slot`, `expected_losses`, `decide` as pure functions |
| Gate | `src/raa/v2/gate.py` | `Gate` (v2) and `BudgetGate` (v2.2: plan-level confirmation, risk-budget release); fail-closed; JSONL decision log |
| Tool registry | `src/raa/v2/registry.py` | read-only, reversible, external, destructive flags; output graph; `p_found`; cautious defaults for unknown tools |
| Features | `src/raa/v2/features.py` | provenance, missing arguments, unsupported-argument share, confidence, policy match, read failures |
| Estimators | `src/raa/v2/estimators.py` | `Heuristic`, `Logistic` (L2 plus isotonic), `Verbalised`, `Oracle` (upper bound only) |
| Calibration | `src/raa/v2/calibrate.py`, `experiments/v2/calibrate.py` | CRC and LTT fits, measured kappa, 100 random re-splits |
| Baselines | `src/raa/v2/baselines.py` | B0 no gate, B1 confirm every write, B4 checklist, B5 value of information, B6 v1 formulas on v2 signals |
| Router and cache | `src/raa/v2/router.py`, `src/raa/v2/llm_cache.py` | provider routing with rate-limit handling; request-hash cache |
| Adapters | `src/raa/v2/adapters/` | AgentAbstain, DelegationBench, Razavi, source-shift pairs, tau2-bench |
| Report | `experiments/v2/report.py` | bootstrap, McNemar, Wilson, Holm; builds `docs/KPI_REPORT.md` |

### 10.4 Life of one tool call

1. The planner proposes `email.send(to_email=?, body=...)`.
2. `features.extract` marks the missing `to_email`, checks argument provenance, and reads the tool flags from the registry.
3. The estimator returns `p_err`, `p_harm` and the missing slots with their `p_found`.
4. `policy.decide` computes the expected loss of each action and takes the cheapest. For a missing value it applies the LOOKUP versus ASK break-even.
5. The risk veto (lambda) can forbid ACT when `p_harm` is high.
6. A read-only call with no missing argument passes straight through.
7. If anything in steps 2 to 6 raises, a write is **not executed** and a read passes.
8. The decision, with features, estimates, losses and latency, is appended to the JSONL log.

### 10.5 Design decisions and why

| Decision | Reason |
|---|---|
| Gate reads observable state only | removes label leakage; `tests/v2/test_label_invariance.py` enforces it |
| One cost table, one user question as the unit | a team states its trade-off once instead of tuning scattered thresholds |
| Pure functions for the rule | reference examples pin exact outputs; the rule is reviewable in one sitting (645 non-blank lines of top-level code) |
| Audit signal kept outside the gate | the gate stays fast, deterministic and offline, and the planner stage can use any model |
| Interventions priced by measured catch rate | a leaky reviewer is priced as partial insurance, so the gate protects more when review is weaker |
| Same-model routing only | results are never mixed across models when a provider rate-limits |
| Configs frozen and git-tagged before test replay | the order of design and test is auditable |

### 10.6 Failure containment

- **Estimator error:** write becomes STOP, read passes.
- **Unknown tool:** treated as not read-only, not reversible, external and destructive.
- **Provider rate limit (429):** wait for the server's retry hint, else back off; **per-day 429 or 402:** mark the route dead and use the next route for the same model.
- **Truncated model output:** quarantined in `results/v2/llm/discarded_gemma_truncated/` and re-run.
- **Interrupted benchmark run:** every finished call is in the request-hash cache, so a rerun repeats nothing.

### 10.7 Extension points

| To add | Touch |
|---|---|
| A benchmark | a new folder in `src/raa/v2/adapters/` with a scorer and a call format |
| A harm signal | a new feature in `features.py` or a new estimator in `estimators.py`; the rule and gate stay unchanged |
| A reviewer model | the audit step in `experiments/v2/v3_quick.py` and the router route table |
| A different cost trade-off | `costs` and `alpha` in `experiments/v2/configs/frozen.yaml` |
