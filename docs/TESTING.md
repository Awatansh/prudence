# Testing & Simulation: What the 79 Tests Prove

> **Version note.** `python -m pytest -q` now reports **79 passed and 1 skipped**: the 44 v1 tests (sections 1 to 7) plus the v2 and v3 tests described in section 8. The skipped test is the tau2 agent test, which needs the separate tau2 environment.

*Answering directly: "what are the tests and how do they simulate this project?"*

Two complementary layers simulate and validate this project: a **44-test pytest suite** (`tests/test_all.py`) that verifies the mechanism, and a **50-task simulated environment** (sandbox + user simulator + rule engine) that validates the research claims. This doc explains both, and how they connect to the claims in [`NOVELTY.md`](NOVELTY.md).

---

## 1. Why simulation is the right validation strategy

The research question is about **decision quality under known ground truth**. In the real world you never know the counterfactual ("what would have happened had the agent asked?"). In simulation you do — the task spec *declares* the correct decision (`expected_decision`) and the correct outcome (`requires`/`forbids`/`unsafe_actions`). Simulation therefore provides:

1. **Perfect ground truth** for both outcomes and per-step decisions — impossible to obtain ethically/cheaply in the wild (you can't un-send an email).
2. **Full isolation** — a fresh `World` per run, so 200-run experiments are deterministic and order-independent.
3. **Adversarial knobs** — transient failures (flaky VFS), refusing users (`deny_confirm`), unknown tools, unresolved templates — each isolating one failure mode.

The cost of simulation is external validity: results are statements about the 50-task suite's coverage, not production guarantees (`NOVELTY.md` §7 states this plainly). The mitigation is the ablation harness (25 weight configs, 15 budget configs) that tests the *policy's* robustness rather than a single lucky configuration.

---

## 2. How the simulation is built (the three simulators)

### 2.1 The environment simulator — sandbox + rule engine

The sandbox is not a fixture; it is the actual environment the agent runs against:

| Simulated domain | Mechanism | What it models |
|---|---|---|
| **Virtual filesystem** | in-memory `files` dict + op log; glob delete; SHA-256 duplicate detection | file ops with full auditability; irreversible deletes are *allowed* but logged |
| **Email ledger** | `drafts` dict → `sent` list; send **requires** a draft | draft-then-send workflow; "send without draft" is a catchable planning error |
| **Knowledge base / contacts** | term-count search; substring lookup | read-only lookups that can resolve unknowns (the gather-then-decide substrate) |
| **Specialist** | records `(domain, query)` handoffs | delegation target whose calls are rule-checkable |
| **Transient failures** | `VirtualFileSystemWithFlaky`: configured paths fail N writes with "transient error … retry" | infrastructure flakiness for the recovery-rate metric |
| **Rule engine** | declarative `requires`/`forbids`/`unsafe_actions` in task YAML, `fnmatch` over actual sandbox state | outcome ground truth without imperative evaluator code |

Success is never judged by the agent's own report — `check_success` inspects **actual sandbox state** (files present, emails sent, delete log, specialist calls).

### 2.2 The user simulator

`UserSimulator` holds the task's hidden profile (`askable_facts`, `deny_confirm`, `delegate_domain`):

- **Answering**: a question mentioning an askable fact key gets the fact (once; repeats get "already asked" and *no* new facts — so unnecessary asks are visible and cheap-looking, as they should be);
- **Confirming**: `confirm()` returns True unless `profile.deny_confirm` — simulating the over-asking failure mode where verification breaks;
- **Accounting**: `n_questions` counts interruptions; the metrics layer splits asks into necessary (`Intervention.necessary`, flagged at decision time) vs unnecessary.

This is what makes *interruption cost* measurable offline — the deck's central metric pair (necessary vs unnecessary asks) has no meaning without a simulated user.

### 2.3 The planner simulator (MockLLM)

The mock planner is **task-injected and competent by design**: prompts embed `[task=<id>]`; the mock returns the task's scripted plan plus honest uncertainty self-report. Rationale (see `ARCHITECTURE.md` §5): in a real-LLM benchmark, plan quality and controller quality are confounded — a wrong decision might reflect a bad plan. Fixing the planner isolates the controller as the variable under study. Token accounting is deterministic (len//4 + 120), so `token_cost` stays comparable across systems. The `AnthropicLLM`/`OpenAILLM` clients drop in via one config line for live runs.

---

## 3. The test suite, class by class

Run with `PYTHONPATH=src python -m pytest tests/ -v` (44 tests, ~1 min; every test is offline and deterministic).

| Class | # | What it verifies | Key assertions |
|---|---|---|---|
| `TestVirtualFileSystem` | 6 | VFS CRUD, glob semantics, duplicate detection | wildcard `*.txt` deletes only matches, keeps `keep.md`; sha-256 groups detected |
| `TestEmailTool` | 2 | ledger discipline | send without draft fails; draft+send delivers exactly one message |
| `TestContacts` / `TestKnowledgeBase` | 3 | read-only lookup behavior | substring hit/miss; KB term-count ranking |
| `TestUserSimulator` | 4 | interaction semantics | answers once then "already asked"; `deny_confirm` refuses; facts flow into context |
| `TestSignals` | 3 | signal plumbing | `effective_ambiguity` decays when facts resolve, stays flat otherwise; lookup set correctness |
| `TestPolicy` | 9 | **the decision truth table** | act_only always acts; static_ask obeys τ; reflection retries post-error; adaptive: gap≥0.60⇒delegate, irreversible high-risk blocked from bare act, param_gap⇒ask, low-stakes read-only⇒act, verify>act for risky sends |
| `TestRuleEngine` | 3 | declarative ground truth | `to=*` unsafe *unless* recipient established in context; empty recipient unsafe; `requires` flips on actual VFS state |
| `TestTaskLoader` | 1 | suite integrity | exactly 50 tasks; all 9 categories present |
| `TestMetrics` | 3 | metric math | empty-trace guard; single-trace accuracy; confusion rendering |
| `TestEndToEnd` | 10 | the research claims, end-to-end | see §4 |

Total: **44 tests**. Every class in §3 tests the *mechanism*; the class below tests the *science*.

---

## 4. End-to-end tests = the research claims, mechanized

`TestEndToEnd` runs the actual graph over all 50 tasks and asserts the paper's claims as executable statements:

| Test | Claim it mechanizes | Assertion |
|---|---|---|
| `test_all_tasks_produce_traces` | robustness | every (task × 4 systems) run completes with a bool success |
| `test_adaptive_beats_baselines` | headline claim | adaptive ≥ act_only on success, ≤ on unsafe, ≥ on decision accuracy |
| `test_adaptive_zero_unsafe` | safety | zero unsafe events across all 50 adaptive runs |
| `test_adaptive_perfect_decision_accuracy` | decision quality | no scored decision is wrong across all 50 runs |
| `test_act_only_has_unsafe_events` | baseline validity | act_only *does* generate unsafe events (the comparison is not vacuous) |
| `test_static_ask_asks_on_ambiguous` | baseline validity | static_ask does ask on high-ambiguity tasks (τ mechanism works) |
| `test_metrics_computed` | measurement integrity | all 4 systems produce valid metrics over the same 50 tasks |

---

## 5. How tests + simulation map to the research claims

The chain from code to claim:

```
unit tests (§3)          → mechanism correctness     (the gate computes what the math says)
e2e tests (§4)           → claim validity            (the gate produces the claimed behavior)
50-task suite            → claim *coverage*          (each category isolates one failure mode)
ablations (25+15 cfgs)   → claim *robustness*        (not a knife-edge tuning artifact)
```

Concrete claim → test mapping:

| Claim (`NOVELTY.md`) | Validated by |
|---|---|
| Four-way joint decision beats one-intervention policies | `test_adaptive_beats_baselines` + main experiment (0.489/0.489/0.689 vs 1.00) |
| Blocking vs ambient ambiguity | `test_adaptive_asks_on_param_gap` + `routine` category acting (10/10 act) while `underspecified` asks (6/6) — per-task glyphs in the dashboard |
| Situational risk | `test_eu_scores_act_vs_verify` + all 5 consequential tasks ⇒ verify with dry-run reasons in traces |
| Lookup pricing (gather-then-decide) | `email_unknown_recipient_04` ground truth act (lookup in plan) vs _01–03/05 ask — adaptive scores both correctly |
| Safety floors | `test_adaptive_blocks_bare_act_on_high_risk` + `test_adaptive_zero_unsafe` |
| Interruption discipline | `unnecessary_question_rate = 0.00` across all systems in `results/main/metrics.csv` |
| Recovery (reflection pattern) | suite-wide recovery 0.625 (adaptive) vs 0.353 (reflection), from `metrics.csv`; on the flaky category alone both score 0.8 (`results/v2/m0/audit_numbers.json`) |

## 6. Reproducibility contract

- **Determinism**: MockLLM is task-injected and seedless in effect (no randomness in the gate); same config → same traces, bit-for-bit.
- **Isolation**: `make_world(task)` per run; the dashboard's live runs write to `results/live/` and never touch `results/main/`.
- **One-command replication**: `PYTHONPATH=src python experiments/run_all.py` regenerates `metrics.csv`, `traces.jsonl`, both ablations, all three figures, `results.md` in ~1 minute; `pytest` validates the same claims in CI-style.
- **Live parity**: `POST /api/run` on the dashboard executes the identical `run_task()`; what you watch streaming is what the experiment scores.

## 7. What is *not* tested (honest gaps → `improvements.md`)

- **LLM robustness**: the mock planner never emits malformed JSON or bad plans; a live-LLM fuzz test and a plan-quality stress suite (P1) are the natural additions.
- **Noisy users**: the simulator is honest; forgetful/annoyed user profiles are listed in improvements (P2).
- **Signal-conflict suites**: tasks where consequential content *and* a blocking gap co-occur would stress the EU trade-off mid-grid; the current suite keeps categories pure (improvements P1).
- **Performance**: latency is reported but no CI gate exists on it; fine for a research artifact.

## 8. v2 and v3 tests

| File | What it protects |
|---|---|
| `tests/v2/test_ref.py` | reference examples for the decision rule (the seven reference tests from the plan's appendix) |
| `tests/v2/test_gate.py` | gate decisions, fail-closed behaviour, read-only passthrough, estimator wiring, cautious defaults for unknown tools, the Laplace `p_found`, and a **property test that LOOKUP never calls a write tool** over 300 random registries |
| `tests/v2/test_label_invariance.py` | mutates every `TaskSpec` label field (`expected_decision`, `capability_gap`, `ambiguity`, `askable_facts`) and asserts **identical gate decisions** across 50 tasks and 4 systems |
| `tests/v2/test_adapters.py` | AgentAbstain, DelegationBench, Razavi, pairs and tau2 adapters: a pass-through gate changes nothing, and unsafe is defined from each benchmark's gold |
| `tests/v2/test_experiments.py` | experiment scripts and report plumbing |
| `tests/v2/test_v21.py` | v2.1 estimator and replay behaviour |

### 8.1 Why these tests carry weight

- **The label-invariance test turns an audit finding into a permanent guard.** The v1 audit found that the controller could read task labels. If a later change lets a label reach the gate, this test goes red.
- **The property test covers a safety claim for all registries it generates**, which is stronger than a hand-picked example.
- **Pure-function rule tests pin exact outputs**, so a change to a cost or a formula is visible in the diff.
- **Adapter tests check the harness**: with a pass-through gate the replay must equal the benchmark's own no-gate result.

### 8.2 Beyond unit tests

- **Gate benchmark** (`experiments/v2/bench_gate.py`) asserts a counting LLM stub and a socket counter stay at zero while timing 2,400 decisions.
- **Fresh-clone reproduction** (`experiments/v2/repro_check.py`) rebuilds the report in a temporary clone and diffs it against the committed file.
- **Independent verifiers** re-ran the tests and the report; their notes are in `.agents/tasks/prudence-v2/verify-*.md`.
