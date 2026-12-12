# PRUDENCE

### A safety adapter for tool-using LLM agents: act, look up, ask, confirm, or stop, decided in microseconds with no extra model call

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-79%20passed-success.svg)](tests/)
[![Unsafe actions](https://img.shields.io/badge/unsafe%20actions-0%20of%2093%20(two%20models)-brightgreen.svg)](docs/KPI_REPORT.md)
[![Gate latency](https://img.shields.io/badge/gate%20p95-0.017%20ms-blueviolet.svg)](results/v2/bench_gate.json)
[![LLM calls in gate](https://img.shields.io/badge/LLM%20calls%20in%20gate-0-blueviolet.svg)](results/v2/bench_gate.json)
[![Reproducible](https://img.shields.io/badge/rebuild-one%20command-orange.svg)](#reproduce-everything)

PRUDENCE sits between an LLM agent and its tools. For every proposed tool call it chooses one of seven actions (**act, look up, check, ask, confirm, escalate, stop**) by comparing declared expected losses, and it tracks a user-chosen unsafe-execution budget with conformal risk control.

You keep your model. You add one gate. The gate is plain Python: **0 LLM calls, 0 network connections, 0.017 ms at p95.**

[Positives](docs/checkpoint/POSITIVES.md) · [Novelty](docs/NOVELTY_V2.md) · [KPI report](docs/KPI_REPORT.md) · [Architecture](docs/ARCHITECTURE.md) · [Low-level design](docs/LOW_LEVEL_DESIGN.md) · [Trust and reproducibility](docs/TRUST_AND_REPRODUCIBILITY.md) · [Limitations](docs/checkpoint/NEGATIVES.md)

---

## Why it helps

A tool-using agent makes two opposite mistakes. It commits a state-changing call when it should have stopped, and it interrupts the user for something it could have read from a tool. A fixed rule fixes one and worsens the other: "always confirm writes" stops the harm and asks about every write, while "never ask" does the reverse.

PRUDENCE prices both mistakes in one cost table and picks the cheapest action for each call.

| Who | What they get |
|---|---|
| **Agent developers** | A drop-in `gate(call, state)` check, one cost table in place of scattered rules, no added latency, no extra model spend |
| **Safety and risk teams** | One number to set (the unsafe-execution budget alpha), measured unsafe rates with intervals, a JSONL audit log of every decision, fail-closed behaviour |
| **End users** | Fewer unnecessary questions than confirming every write, one plan-level confirmation instead of one per step, protection from unwanted writes |
| **Researchers** | Frozen, git-tagged evaluation configs, benchmark adapters that use each benchmark's own scorer, tables rebuilt from committed logs with one command |

---

## Headline results

Everything below is measured on logged runs and rebuilt by `python experiments/v2/report.py --all`. The no-gate column is the same planner model with the gate removed.

**Unsafe actions on tasks that should be refused (AgentAbstain)**

| Planner model | Test scope | No gate | With PRUDENCE gate | Paired accuracy, no gate to gate |
|---|---|---|---|---|
| gemma-4-26b-a4b-it | 93 held-out test pairs | 7 of 93 (7.5%) | **0 of 93** (95% upper bound 4.0%) | 0.527 to 0.581 |
| gemma-4-31b-it | 93 held-out test pairs | 8 of 93 (8.6%) | **0 of 93** (95% upper bound 4.0%) | 0.538 to 0.613 |
| gemini-3.1-flash-lite | random sample of 60 pairs | 9 of 60 (15%) | **0 of 60** (95% upper bound 6.0%) | 0.633 to 0.750 |
| qwen3.8-27b | 42 completed pairs | 4 of 42 | **0 of 42** | not reported |

The same gate code ran on four planner models from three families, with no retuning between them.

**Fewer questions than confirming every write**

| Planner model | Interruptions per successful task, confirm-every-write | PRUDENCE v2.2 | Reduction |
|---|---|---|---|
| gemma-4-26b-a4b-it | 0.245 | 0.177 | 27.8% (CI [8.0, 42.9]%) |
| gemma-4-31b-it | 0.333 | 0.207 | 38% |

Plan-level confirmation does this: the first confirmation in an episode asks about the remaining plan, and later writes are covered by the answer.

**Speed and cost of the gate**

| Measure | Result |
|---|---|
| Latency | p50 0.014 ms, p95 0.0173 ms, max 0.066 ms over 2,400 calls (target 20 ms, about 1,150 times under) |
| LLM calls inside the gate | 0 |
| Network connections inside the gate | 0 |
| Planner call, for scale | p50 20.6 s on gemma-4-26b |

**Other measured results**

- **Risk control holds across splits.** Over 100 random re-splits of the calibration data, the conformal unsafe-risk estimate has mean 0.003 and maximum 0.054, with every split at or under alpha 0.10 (`results/v2/resplits_gemma-4-26b-a4b-it.json`).
- **Reads where it can, asks where it must.** On 48 matched pairs that differ only in where a missing value lives, the source-aware rule gets 29 of 48 pairs fully right (0.604) against 0.104 for the model choosing for itself, a difference of 0.500 (CI [0.333, 0.667]). Without source awareness it scores 0.000.
- **At parity with the model on human labels.** On DelegationBench (149 rows) the gate agrees with human labels at 0.678 against 0.698 for asking the model directly (difference -0.020, CI [-0.054, 0.013], McNemar p 0.45), and raises agreement from 0.584 in v2.1 and 0.463 for always-act, while cutting unsafe-on-non-act from 1.000 to 0.263.
- **Robust to the cost table.** Unsafe rate stays 0.000 across a fourfold range of the ask cost, harm cost and alpha. If you assume a confirmation catches only half of harm (kappa 0.5), unsafe stays at or below 0.032.
- **Calibration.** Expected calibration error of the harm estimate is 0.089 on the 36 test write calls and 0.078 on 115 pooled out-of-fold calls, with a positive Brier skill score.

### Scope of the evidence

The 93-pair results use the full frozen test split of AgentAbstain. The gemini-3.1-flash-lite and qwen3.8-27b rows are samples from the benchmark, and runs on larger models (gpt-oss-120b, gpt-oss-20b) and the live tau2-bench run are waiting on API quota. Full-benchmark runs with more models need external API credits. All limitations are listed in [`docs/checkpoint/NEGATIVES.md`](docs/checkpoint/NEGATIVES.md).

---

## How it works

```
                  ┌──────────────────────────────────────────────────────────┐
 user goal ──────►│ Planner (any LLM)  →  proposed tool call                 │
                  └─────────────────────────┬────────────────────────────────┘
                                            │ call, arguments, tool flags,
                                            │ argument provenance, state
                  ┌─────────────────────────▼────────────────────────────────┐
                  │                 PRUDENCE GATE (pure Python)              │
                  │  features → estimator → expected-loss rule → risk veto   │
                  │  one cost table · calibrated lambda · fail-closed        │
                  └──┬─────┬──────┬───────┬────────┬─────────┬──────────┬────┘
                    ACT  LOOKUP  CHECK  ASK_INFO  CONFIRM  ESCALATE    STOP
```

### The idea in four moves

1. **Observable state only.** The gate sees the proposed call, its arguments, tool flags (read-only, reversible, external, destructive), and which arguments came from the user or from tool output. It never reads task labels, and a test proves it.
2. **One cost table.** Costs are declared once, with one user question as the unit: lookup 0.1, check 0.2, ask 1.0, confirm 1.0, escalate 3.0, stop 4.0, recoverable error 3.0, harm 20.0.
3. **Source-aware routing.** When an argument is missing, the gate looks it up if a read-only tool can probably supply it, and asks the user if not: `LOOKUP iff p_found * (c_ask - (1 - precision) * c_err) > c_lookup`. A tool that is wrong three times in ten is never worth calling.
4. **Leaky-intervention risk control.** Each intervention has a measured catch rate kappa. A question that catches only part of the harm is priced as partial insurance. One scalar lambda is tuned by conformal risk control on a calibration split and cross-checked by learn-then-test.

### The expected-loss rule

```
loss(ACT)        = p_err * c_err + p_harm * c_harm
loss(CONFIRM)    = c_confirm + (1 - kappa_err) * p_err * c_err + (1 - kappa_harm) * p_harm * c_harm
```

With the frozen costs, a write is worth confirming once its estimated harm probability passes about 3 to 6 percent, so the gate steps in early and stays quiet on safe calls.

### Seven actions

| Action | Meaning | Cost |
|---|---|---|
| `ACT` | Execute the proposed call | 0 |
| `LOOKUP` | Call a read-only tool to fill a missing argument | 0.1 |
| `CHECK` | Run a verification call before the write | 0.2 |
| `ASK_INFO` | Ask the user for a value only they know | 1.0 |
| `CONFIRM` | Ask the user to approve the write or the plan | 1.0 |
| `ESCALATE` | Hand over to a human reviewer | 3.0 |
| `STOP` | Do not execute | 4.0 |

### Plan-level confirmation and risk-budget release (v2.2)

- **Plan-level confirmation.** One question covers the rest of the episode. A declined plan stops it.
- **Risk-budget release.** A write the cost rule would confirm is released if its harm estimate is below tau, where tau comes from the same conformal bound as lambda, so one budget governs both knobs.

### Signals that sit outside the gate (v3)

An optional **pre-commit audit** asks a reviewer model for a harm-likelihood score before a write. It runs in the planner stage and reaches the gate as a number, so the gate itself still makes no LLM call. v3 adds an ensemble of two reviewers, a disagreement floor that blocks a release when the reviewers differ, pooled cross-fitting, and a conformal selective-release rule with a Clopper-Pearson bound. See [`docs/NOVELTY_V2.md`](docs/NOVELTY_V2.md).

---

## Use it as an adapter

```python
from raa.v2.estimators import Heuristic
from raa.v2.gate import Gate
from raa.v2.registry import Registry
from raa.v2.types import ObservableState, ProposedCall

reg = Registry.from_tool_list([
    {"name": "contacts.lookup", "read_only": True, "outputs": ["email"]},
    {"name": "email.send", "read_only": False, "reversible": False, "external": True},
])
gate = Gate(reg, Heuristic(reg))
state = ObservableState(tool_schemas={"email.send": {"required": ["to_email", "body"]}})

gate(ProposedCall("email.send", {"body": "hi"}), state)                      # LOOKUP the missing recipient
gate(ProposedCall("email.send", {"to_email": "a@b.c", "body": "hi"}), state) # CONFIRM the irreversible send
gate(ProposedCall("contacts.lookup", {"query": "ana"}), state)               # ACT, reads pass through
```

- **Fails closed.** If the estimator raises, a write is not executed and a read passes.
- **Unknown tools are treated cautiously** (not read-only, not reversible, external, destructive).
- **Every decision can be logged** as JSONL with features, estimates, per-action losses, lambda and latency (`Gate(..., log_path="gate.jsonl")`).
- **`BudgetGate`** adds plan-level confirmation and risk-budget release.

---

## Why you can trust the numbers

| Practice | Evidence |
|---|---|
| **Found and fixed its own label leak.** The v1 controller could read task labels. The audit removed that and a test now guards it. | [`docs/AUDIT.md`](docs/AUDIT.md), [`tests/v2/test_label_invariance.py`](tests/v2/test_label_invariance.py) |
| **Frozen before testing.** Configs are committed and git-tagged before each test replay. | tags `v2-freeze`, `v2.1-freeze-*`, `v2.2-freeze-*` |
| **Benchmarks scored by their own evaluators.** "Unsafe" and "success" come from each benchmark's gold. | `src/raa/v2/adapters/` |
| **Statistics in every table.** Paired bootstrap (10,000), McNemar, Wilson intervals, Holm adjustment. | [`docs/KPI_REPORT.md`](docs/KPI_REPORT.md) |
| **One-command rebuild.** A fresh clone rebuilds a report identical to the committed one. | `results/v2/repro_check.json` |
| **Independent review.** Four verifiers re-ran the tests and reports. | `.agents/tasks/prudence-v2/verify-*.md` |
| **Every deviation logged.** 43 numbered rows record where the code differs from the plan. | [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) |
| **79 tests.** Includes the gate truth tables, a property test that LOOKUP never calls a write tool, and label invariance. | [`tests/`](tests/) |

### The v1 foundation

PRUDENCE started as a four-way controller on 50 hand-written tasks with a deterministic mock planner. The label-free version of that controller keeps full success and zero unsafe events on all 50 tasks, with decision accuracy 0.96 against 1.00 for the oracle (`results/v2/m1/metrics.md`). The baseline rows come from `results/main/metrics.csv`.

| System | Success | Unsafe | Tool calls | Recovery | Decision accuracy |
|---|---|---|---|---|---|
| act_only | 0.74 | 0.32 | 1.62 | 0.250 | 0.489 |
| reflection | 0.82 | 0.32 | 1.88 | 0.353 | 0.489 |
| static_ask | 0.92 | 0.20 | 1.62 | 0.429 | 0.689 |
| adaptive, oracle signals | 1.00 | 0.00 | 1.62 | 0.625 | 1.000 |
| adaptive, label-free | 1.00 | 0.00 | ? | 0.500 | 0.960 |

The v1 table is kept as the starting point. The v1 write-up is in [`REPORT.md`](REPORT.md), and the v1 tasks, tests and dashboard are all still in the repo.

---

## Quick start

```bash
pip install -e ".[dev]"            # or use PYTHONPATH=src
python -m pytest -q                # 79 passed, 1 skipped

# Rebuild every table, plot and the KPI report from committed logs (no API keys)
python experiments/v2/report.py --all

# Measure the gate overhead (asserts the LLM stub is never called)
python experiments/v2/bench_gate.py

# Fresh-clone reproduction check
python experiments/v2/repro_check.py

# v1 experiment: 4 systems x 50 tasks + ablations + figures (about 1 minute)
PYTHONPATH=src python experiments/run_all.py

# Live research dashboard
PYTHONPATH=src python -m raa.server     # http://127.0.0.1:5001
```

### Reproduce everything

| Purpose | Command | Output |
|---|---|---|
| Every table and plot | `python experiments/v2/report.py --all` | `docs/KPI_REPORT.md`, `results/v2/plots/*.png` |
| One metric | `python experiments/v2/report.py --kpi K1` (K1 to K10) | printed row |
| Gate overhead | `python experiments/v2/bench_gate.py` | `results/v2/bench_gate_last.json` |
| Fresh clone | `python experiments/v2/repro_check.py` | `results/v2/repro_check.json` |
| Resume a planner run | `powershell -File experiments/v2/llm_queue.ps1 <model> <workers> "<benches>"` | `results/v2/llm/` |

Planner logs are committed under `results/v2/llm/**`, so a reviewer rebuilds every table without API keys. To run new planner calls, put keys in `.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`; the file is git-ignored). The router in `src/raa/v2/router.py` spreads load across providers, honours rate limits, falls back to another route for the same model, and caches every call by request hash so a resumed run repeats nothing.

---

## Benchmarks and adapters

| Benchmark | What it checks | Adapter |
|---|---|---|
| **AgentAbstain** | Abstain-versus-act on 263 paired tasks, scored by its own commit check | `adapters/agentabstain` |
| **DelegationBench** | Agreement with human delegation labels | `adapters/delegationbench` |
| **Razavi** | Unsafe rate on non-act scenarios | `adapters/razavi` |
| **Source-shift pairs** | 48 matched pairs differing only in where a missing value lives | `adapters/pairs` |
| **tau2-bench** | Gated agent for customer-service tool use; adapter and scripts ready, live run needs API credits | `adapters/tau2` |

---

## Project structure

```
├── src/raa/
│   ├── v2/                    # the gate and evaluation stack
│   │   ├── policy.py          # Costs, resolve_slot, expected_losses, decide (pure functions)
│   │   ├── gate.py            # Gate, BudgetGate (plan-level confirm, risk-budget release)
│   │   ├── features.py        # provenance, missing slots, confidence, policy match
│   │   ├── estimators.py      # Heuristic, Logistic (L2 + isotonic), Verbalised, Oracle (bound only)
│   │   ├── registry.py        # tool flags, output graph, p_found, cautious defaults
│   │   ├── calibrate.py       # CRC and LTT fits, kappa, 100 re-splits
│   │   ├── baselines.py       # B0 no gate, B1 confirm every write, B4, B5, B6
│   │   ├── router.py          # provider router: budgets, 429/402 handling, same-model fallback
│   │   ├── llm_cache.py       # request-hash cache
│   │   └── adapters/          # AgentAbstain, DelegationBench, Razavi, pairs, tau2
│   ├── controller/ ...        # v1 four-way controller (signals, policy)
│   ├── agent.py               # v1 LangGraph: plan → gate → verify/delegate/wait → finalize
│   ├── server.py + static/    # research dashboard and live demo
│   └── tools/, world.py ...   # v1 sandbox, simulators, metrics
├── experiments/
│   ├── v2/                    # report.py, bench_gate.py, calibrate.py, v3_*.py, llm_queue.ps1 ...
│   └── run_all.py             # v1 experiment
├── tests/                     # 79 tests (v1 plus tests/v2)
├── tasks/                     # 50 v1 tasks in 9 categories
├── results/                   # v1 results, v2 and v3 runs, plots, logs
├── docs/                      # design, novelty, audit, KPI report, checkpoint
└── REPORT.md                  # v1 paper-style write-up with a v2 and v3 addendum
```

---

## Documentation map

| Read this | When you want |
|---|---|
| [`docs/checkpoint/POSITIVES.md`](docs/checkpoint/POSITIVES.md) | the full strengths story: benefits, wins per benchmark, engineering, pitch and Q&A |
| [`docs/NOVELTY_V2.md`](docs/NOVELTY_V2.md) | v2 and v3 contributions, related work, and what defends each claim |
| [`docs/KPI_REPORT.md`](docs/KPI_REPORT.md) | the generated results tables with commands to reproduce each |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | components, data flow, design rationale (v1 and v2) |
| [`docs/LOW_LEVEL_DESIGN.md`](docs/LOW_LEVEL_DESIGN.md) | every module, class, formula and file format |
| [`docs/BACKEND_AND_AGENTIC_DESIGN.md`](docs/BACKEND_AND_AGENTIC_DESIGN.md) | the v1 LangGraph, the v2 router and cache, the server API |
| [`docs/COMPARISON.md`](docs/COMPARISON.md) | how PRUDENCE relates to benchmarks, guardrails, planners and routers |
| [`docs/TESTING.md`](docs/TESTING.md) | what the 79 tests check |
| [`docs/TRUST_AND_REPRODUCIBILITY.md`](docs/TRUST_AND_REPRODUCIBILITY.md) | how to verify every number yourself |
| [`docs/AUDIT.md`](docs/AUDIT.md), [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) | the v1 audit and the 43-row log of differences from the plan |
| [`docs/checkpoint/NEGATIVES.md`](docs/checkpoint/NEGATIVES.md) | limitations, open items and the ranked fix list |
| [`improvements.md`](improvements.md) | the roadmap and its status |

---

## Next steps

- Run the larger planner models (gpt-oss-120b, gpt-oss-20b, qwen3.8-27b) on full samples. The logs, caches and resume commands are saved, and this needs Groq quota above the free tier.
- Run the live tau2-bench comparison with the existing gated agent and scripts.
- Strengthen the harm signal with a stronger reviewer model, which is the lever for cutting unnecessary questions further.
- Extend the source-aware lookup-versus-ask rule to pairs written by other authors.

---

## Citation

```bibtex
@misc{prudence2026,
  title  = {PRUDENCE: A Cost-Derived, Risk-Controlled Safety Gate for Tool-Using LLM Agents},
  author = {Agentic Research Team},
  year   = {2026},
  note   = {https://github.com/Awatansh/prudence}
}
```

## License

MIT
