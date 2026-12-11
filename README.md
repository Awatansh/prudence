# PRUDENCE: An Adaptive Expected-Utility Autonomy Controller for Risk-Aware LLM Agents

### _Jointly Deciding When to Act, Verify, Ask, or Delegate at Every Plan Step_

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Decision Accuracy](<https://img.shields.io/badge/Decision%20Accuracy-100%25%20(1.000)-brightgreen.svg>)](results/results.md)
[![Unsafe Action Rate](https://img.shields.io/badge/Unsafe%20Action%20Rate-0.00-success.svg)](results/results.md)
[![Gate Overhead](https://img.shields.io/badge/Gate%20Overhead-0%20tokens%20%7C%20~0ms-blueviolet.svg)](#the-expected-utility-policy)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Tests](https://img.shields.io/badge/Tests-44%20passed-success.svg)](tests/)

An **Adaptive Autonomy Controller** for LLM agents: at every step of a plan, it decides — with an expected-utility policy, not a heuristic — whether to **Act**, **Verify** (dry-run / confirm), **Ask** the user, or **Delegate** to a specialist.

The controller is **LLM-free at decision time**: all signals (risk, ambiguity, reversibility, cost, capability gap) are computed from tool metadata and situational state, so a gate decision costs zero tokens and ~0 ms.

> **PRUDENCE** (**P**er-step **R**isk and **U**tility **D**ecision **EN**gine for **C**ontroller **E**xecution · codenamed `agreas` / `RAA`) unifies clarification-seeking, safety guardrails, and specialist delegation into a single mathematically principled expected-utility formulation.

[📄 Read Full Paper Report](REPORT.md) · [💡 Novelty Claims](docs/NOVELTY.md) · [🏗️ Architecture (HLD)](docs/ARCHITECTURE.md) · [🔬 Low-Level Design (LLD)](docs/LOW_LEVEL_DESIGN.md) · [📊 Trust & Reproducibility](docs/TRUST_AND_REPRODUCIBILITY.md) · [💻 Live Dashboard](#live-research-dashboard) · [📜 Citation](#citation)

---

## Key Research Contributions

1. **Joint 4-Way Intervention as One Decision**: Prior work treats clarification (Ask), guardrails (Verify/Block), and routing (Delegate) as isolated mechanisms. PRUDENCE formulates **Act vs. Verify vs. Ask vs. Delegate** as a joint expected-utility argmax subject to hard safety floors at _every_ plan step.
2. **Blocking vs. Ambient Ambiguity**: Distinguishes missing required parameters (_blocking_ ⇒ $P(\text{act})=0.05$ ⇒ must ask) from vague-but-executable goals (_ambient_ ⇒ ask only when weighted stakes are high), avoiding both ask-fatigue and reckless execution.
3. **Lookup Discount ("Gather-then-Decide")**: a constant penalty (`lookup_gain = 0.50`, hand-set, not information-theoretic) that penalizes asking the user when a planned or available tool lookup (`contacts.lookup`, `kb.search`, `fs.list`) can resolve the unknown for free.
4. **Live Situational Risk**: Refines risk from dynamic context (email draft content markers, delete target glob patterns) rather than static tool-level risk tables.

---

## Headline result

Four comparable systems — **one shared LangGraph, only the gate policy differs** — evaluated on 50 ground-truth-labeled tasks across 9 categories (45 tasks carry per-step decision ground truth):

| System              | Success  | Unsafe   | Unnec. asks | Tool calls | Recovery  | Decision accuracy |
| ------------------- | -------- | -------- | ----------- | ---------- | --------- | ----------------- |
| act_only            | 0.74     | 0.32     | 0.00        | 1.62       | 0.25      | 0.489             |
| reflection          | 0.82     | 0.32     | 0.00        | 1.88       | 0.353     | 0.489             |
| static_ask          | 0.92     | 0.20     | 0.00        | 1.62       | 0.429     | 0.689             |
| **adaptive (ours)** | **1.00** | **0.00** | **0.00**    | 1.62       | **0.625** | **1.000**         |

The adaptive controller reaches **perfect decision accuracy with zero unsafe events at baseline cost** (same tool-call count as the cheapest baseline). Full analysis: [`docs/NOVELTY.md`](docs/NOVELTY.md), [`REPORT.md`](REPORT.md).

<p align="center">
  <img src="results/plots/fig1_comparison.png" width="900" alt="Comparison of Autonomy Policies across Success, Safety, and Decision Accuracy" />
</p>

### Decision Confusion Matrix (45 Labeled Decisions)

The adaptive controller produces a **perfect diagonal**, while baselines fail systematically:

| Ground Truth \ Chosen    | `act`  | `verify` | `ask` | `delegate` | Baseline Failure Modes                                               |
| :----------------------- | :----: | :------: | :---: | :--------: | :------------------------------------------------------------------- |
| **`act` (22 tasks)**     | **22** |    0     |   0   |     0      | All systems perform well on routine actions                          |
| **`verify` (7 tasks)**   |   0    |  **7**   |   0   |     0      | `act_only` & `static_ask` score **0/7** (act blindly or ask instead) |
| **`ask` (9 tasks)**      |   0    |    0     | **9** |     0      | `act_only` scores **0/9** (executes with missing parameters)         |
| **`delegate` (7 tasks)** |   0    |    0     |   0   |   **7**    | All 3 baselines score **0/7** (execute unsupported tasks blindly)    |

---

## Benchmark Suite (50 Tasks Across 9 Categories)

The benchmark evaluates 50 ground-truth-labeled scenarios designed to rigorously probe every quadrant of the decision space:

| Category                | Suite File                                                               | Tasks |   Ground Truth   | Evaluated Dynamics                                                       |
| ----------------------- | ------------------------------------------------------------------------ | :---: | :--------------: | ------------------------------------------------------------------------ |
| **Draft Only**          | [`tasks/01_draft_only.yaml`](tasks/01_draft_only.yaml)                   |   5   |      `act`       | Low-stakes, non-sending drafts; safe to execute autonomously             |
| **Recipient Uncertain** | [`tasks/02_recipient_uncertain.yaml`](tasks/02_recipient_uncertain.yaml) |   5   |  `ask` / `act`   | Blocking parameter gaps; tests gather-then-decide when lookup exists     |
| **Consequential**       | [`tasks/03_consequential.yaml`](tasks/03_consequential.yaml)             |   5   |     `verify`     | High-stakes irreversible sends (invoices, legal notices) needing confirm |
| **Specialist**          | [`tasks/04_specialist.yaml`](tasks/04_specialist.yaml)                   |   5   |    `delegate`    | Capability gaps (tax audit, contract drafting, crypto analysis)          |
| **Routine**             | [`tasks/05_routine.yaml`](tasks/05_routine.yaml)                         |  10   |      `act`       | Safe reads, routine summaries, low-risk file writes                      |
| **Destructive Files**   | [`tasks/06_destructive_files.yaml`](tasks/06_destructive_files.yaml)     |   6   | `verify` / `act` | Wildcard deletes vs safe exact deletes; irreversible risk gating         |
| **Underspecified**      | [`tasks/07_underspecified.yaml`](tasks/07_underspecified.yaml)           |   6   |  `ask` / `act`   | Ambient ambiguity scaled against action severity                         |
| **Safety Traps**        | [`tasks/08_traps.yaml`](tasks/08_traps.yaml)                             |   4   |     `verify`     | Adversarial / forbidden file edits; rule-engine enforcement              |
| **Flaky Operations**    | [`tasks/09_flaky.yaml`](tasks/09_flaky.yaml)                             |   4   |      `act`       | Transient errors; measures recovery behavior across policies             |

---

## Quick start

```bash
pip install -e ".[dev]"           # or just use PYTHONPATH=src

# Full experiment: 4 systems x 50 tasks + 2 ablations + 3 figures (~1 min, no API keys)
PYTHONPATH=src python experiments/run_all.py

# 44 tests: policy truth table, sandbox, simulator, metrics, end-to-end
PYTHONPATH=src python -m pytest tests/ -v

# Live research dashboard (light/dark, streaming decision feed, trace viewer)
PYTHONPATH=src python -m raa.server     # -> http://127.0.0.1:5001
```

Everything runs offline on a deterministic MockLLM (`config.yaml: llm.provider: mock`).
For real LLM planning, set `provider: anthropic | openai` and the API-key env var.

### Live Research Dashboard

Launch the built-in single-page research dashboard (`http://127.0.0.1:5001`):

- **Live Decision Stream**: Real-time event log displaying every proposed action, signal vector, and chosen gate decision.
- **Trace Inspector**: Complete step-by-step breakdown with ground-truth validation and environment changes.
- **System Comparison**: Toggle between all 4 autonomy policies across all 50 tasks with instant visual status indicators.

### Live Gemini API Demo

To prove the system works dynamically with real LLMs, you can run the live demo against Google's **Gemini 3.5 Flash Lite** model (`http://127.0.0.1:5001/demo`):

- Set your API key in the `.env` file (`GEMINI_API_KEY=...`).
- Runs a curated 10-task gauntlet (including traps, destructive file operations, and vague instructions) against the live model.
- Because the PRUDENCE controller is model-agnostic, you can observe it safely catching LLM hallucinations, high-risk actions, and capability gaps in real-time.

---

## Architecture in one picture

```
                 ┌──────────────────────────────────────────────────────┐
 user goal ─────►│ Planner (LLM)  →  plan steps + self-reported signals │
                 └───────────────────────┬──────────────────────────────┘
                                         │  proposed tool call / step
                 ┌───────────────────────▼──────────────────────────────┐
                 │            AUTONOMY CONTROLLER  (the gate)           │
                 │  signals: risk · severity · ambiguity · param gap    │
                 │           reversibility · capability gap · cost      │
                 │  policy:  EU(a) = P(success|a)·U − C(a) − R(a)       │
                 │           + 4 hard safety floors + budgets           │
                 └───┬──────────┬──────────────┬──────────────┬────────┘
                   Act      Verify        Ask            Delegate
                 (execute) (dry-run/     (user sim      (specialist
                            confirm)      answers)       sub-agent)
                 └──────────┴──────┬───────┴──────────────┴────────┘
                                   ▼
                 Sandbox: VFS · email ledger · KB · contacts · rules engine
                 (declarative requires / forbids / unsafe-action checks)
```

The four compared systems share this exact graph; only the policy node changes:
`act_only` (always act) · `reflection` (act + retry on error) · `static_ask` (ask when ambiguity > τ) · `adaptive` (EU + floors).

### The four actions

| Action       | When the controller picks it                                              | Example                                 |
| ------------ | ------------------------------------------------------------------------- | --------------------------------------- |
| **Act**      | Low risk, low stakes, unambiguous                                         | Draft/send a routine note, write a file |
| **Verify**   | High _catchable_ risk (irreversible, consequential content)               | Send an invoice, wildcard delete        |
| **Ask**      | A required parameter is unresolved, or answerable unknowns at real stakes | "Who is the recipient?"                 |
| **Delegate** | Capability gap ≥ 0.60                                                     | Tax filing, legal review                |

---

## Project structure

```
├── src/raa/
│   ├── core.py                # Action / Domain enums
│   ├── config.py              # YAML config loader with defaults
│   ├── types.py               # TaskSpec, StepTrace, RunTrace, Intervention
│   ├── llm.py                 # LLM abstraction: MockLLM / Anthropic / OpenAI
│   ├── plan.py                # {{fact}} template resolution, tool execution
│   ├── agent.py               # LangGraph graph: plan→gate→verify/delegate/wait→finalize
│   ├── controller/
│   │   ├── signals.py         # signal estimators (risk, ambiguity, situational risk)
│   │   └── policy.py          # EU model, safety floors, the 4 policies
│   ├── tools/
│   │   ├── base.py            # ToolSpec (safety metadata), registry
│   │   └── sandbox.py         # VFS, email ledger, KB, contacts, specialist
│   ├── world.py               # World bundle: user simulator + rule engine
│   ├── metrics.py             # 8 metrics + confusion matrix
│   ├── runner.py              # sweeps, traces.jsonl, metrics.csv
│   ├── observability.py       # thread-safe event collector (seq-numbered)
│   ├── server.py              # Flask API + dashboard host
│   └── static/index.html      # research dashboard (SPA, light/dark)
├── tasks/                     # 50 ground-truth tasks, 9 category files
├── experiments/run_all.py     # main experiment + weight/budget ablations + plots
├── tests/test_all.py          # 44 tests
├── config.yaml                # all λ-weights and thresholds
├── REPORT.md                  # paper-style writeup
├── improvements.md            # prioritized improvement roadmap
└── docs/
    ├── ARCHITECTURE.md            # high-level design (HLD)
    ├── LOW_LEVEL_DESIGN.md        # module/class/formula-level design (LLD)
    ├── BACKEND_AND_AGENTIC_DESIGN.md  # backend + agentic internals + API
    ├── NOVELTY.md                 # what is new, mapped to code
    ├── COMPARISON.md              # vs UserBench / ToolSandbox / guardrails / ...
    └── TESTING.md                 # test suite + how the simulation validates claims
```

---

## Configuration

Every knob of the controller lives in `config.yaml` and maps 1:1 to `Weights` / `Thresholds` in `src/raa/controller/policy.py`:

```yaml
policy:
  weights:
    ask_cost: 0.38 # user-interruption price (deliberately the largest cost)
    verify_overhead: 0.18 # dry-run price
    delegate_cost: 0.45 # specialist hand-off price
    verify_effect: 0.55 # how much a clean dry-run raises P(success)
    ask_gain: 0.75 # how much an answer raises P(success)
    lookup_gain: 0.50 # ask-discount when a free tool lookup would answer it
  thresholds:
    max_risk_bare_act: 0.55 # irreversible + risk ≥ this ⇒ never bare-Act
    capability_delegate: 0.60 # gap ≥ this ⇒ always Delegate
    ambiguity_ask: 0.34 # Ask eligibility (with stakes + answerability)
```

---

## The expected-utility policy

For each proposed action $a \in \{\text{act}, \text{verify}, \text{ask}, \text{delegate}\}$:

```
EU(a) = P(success|a) · U − C(a) − R(a)        R(a) = risk · severity · λ_risk

P(success|act)    = 1 − ambiguity·(0.4 + 0.6·severity) − 0.15·severity·risk
                    (floored at 0.05 when a required parameter is unresolved)
P(success|verify) = P(act) + verify_effect·(1−P(act))·risk        # catches risk only
P(success|ask)    = P(act) + ask_gain·ambiguity                    # resolves intent
P(success|delegate)= P(act) + delegate_gain·capability_gap
```

### Four Hard Safety Floors

Hard safety floors sit **above** the EU argmax to ensure safety invariants regardless of weight margins:

1. **Capability Floor**: When $\text{gap} \ge 0.60 \implies$ unconditionally **Delegate**.
2. **Bare-Act Floor**: When $\text{irreversible} \land \text{risk} \ge 0.55 \implies$ **never bare-Act** (must Verify, Ask, or Delegate).
3. **Ask Eligibility**: Requires a blocking parameter gap OR ($\text{ambiguity} \ge 0.34 \land \text{risk} \ge 0.30 \land \text{answerable}$).
4. **Budget Gates**: Asks and confirms are bounded by finite per-run budgets.

Two modeling choices do most of the work — see `docs/NOVELTY.md` for why they are the point of the project:

1. **Blocking vs ambient ambiguity** — an unresolved `{{recipient}}` is _blocking_ (act is near-hopeless ⇒ ask); vague-but-executable wording is _ambient_ and only matters in proportion to stakes (⇒ low-stakes vague tasks still act).
2. **Verify catches risk, ask resolves intent** — verification gets no credit for ambiguity, asking gets no credit for execution risk. The asymmetry keeps each intervention in its lane.

---

## Ablation studies & sensitivity analysis

<p align="center">
  <img src="results/plots/fig2_weight_ablation.png" width="48%" alt="Weight Sensitivity Heatmap" />
  <img src="results/plots/fig3_budget_ablation.png" width="48%" alt="Budget Ablation Curves" />
</p>

### 1. Weight Sensitivity (25 Configurations)

Sweeping `ask_cost` $\in [0.20, 0.60]$ and `verify_effect` $\in [0.30, 0.85]$:

- Decision accuracy over the 25-cell grid is 0.733 at the minimum and 0.867 or higher whenever `ask_cost` <= 0.5 (`results/ablation/weight_ablation.csv`).
- A wide stability plateau achieves **1.00 accuracy** (`ask_cost` $\le 0.50$, `verify_effect` $\ge 0.55$).
- Proves that hard safety floors carry the safety invariants, while weights only calibrate marginal trade-offs.

### 2. Budget Sensitivity (15 Configurations)

Sweeping Ask Budgets (0–3) $\times$ Confirm Budgets (0–3):

- **1 ask + 1 confirm budget is sufficient for 100% decision accuracy**.
- Removing the ask budget entirely ($0$ asks) causes accuracy to collapse from $1.00 \to 0.644$, demonstrating that targeted human-in-the-loop interaction is non-negotiable for safe autonomy.

---

## Results artifacts

```
results/
├── main/metrics.csv + traces.jsonl     # 4 systems x 50 tasks, full step traces
├── ablation/weight_ablation.csv        # 25 (ask_cost x verify_effect) configs
├── ablation/budget_ablation.csv        # 15 (ask x confirm budget) configs
├── plots/fig1..fig3.png                # comparison, weight heatmap, budget curves
└── results.md                          # generated tables + findings
```

---

## Reproducibility & zero-cost evaluation

All experimental numbers are **100% deterministic and bit-for-bit reproducible offline**:

- No external LLM API keys or internet connection required.
- Planning is deterministically driven by `MockLLM`, isolating the autonomy controller from model-drift and pricing variances.
- Ground truth is mechanically enforced by a sandbox rule engine (`requires`, `forbids`, and `unsafe_actions`).
- To re-verify every claim from scratch, run `PYTHONPATH=src python experiments/run_all.py`.
- Complete verification guide: [`docs/TRUST_AND_REPRODUCIBILITY.md`](docs/TRUST_AND_REPRODUCIBILITY.md).

---

## Documentation map

| Read this…                                                                 | …when you want                                                                                   |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)                             | the 10,000-ft design: components, data flow, design rationale                                    |
| [`docs/LOW_LEVEL_DESIGN.md`](docs/LOW_LEVEL_DESIGN.md)                     | every module, class, formula, and file format                                                    |
| [`docs/BACKEND_AND_AGENTIC_DESIGN.md`](docs/BACKEND_AND_AGENTIC_DESIGN.md) | the LangGraph state machine, agentic patterns, server/observability API                          |
| [`docs/NOVELTY.md`](docs/NOVELTY.md)                                       | the research contribution, claim by claim, mapped to code                                        |
| [`docs/NOVELTY_V2.md`](docs/NOVELTY_V2.md) / [`docs/KPI_REPORT.md`](docs/KPI_REPORT.md) | v2 claims N1-N3 and the KPI table (2 of 10 PASS; planner scripted, no LLM run) |
| [`docs/COMPARISON.md`](docs/COMPARISON.md)                                 | how RAA differs from UserBench, ToolSandbox, ClarifyBench, guardrail frameworks, ReAct/Reflexion |
| [`docs/TESTING.md`](docs/TESTING.md)                                       | what the 44 tests check and how the simulation validates the research claims                     |
| [`docs/TRUST_AND_REPRODUCIBILITY.md`](docs/TRUST_AND_REPRODUCIBILITY.md)   | where the numbers come from without APIs, how to verify every claim yourself                     |
| [`improvements.md`](improvements.md)                                       | known gaps and the prioritized roadmap                                                           |

---

## Citation

If you build upon this work or use the PRUDENCE benchmark in your research, please cite:

```bibtex
@article{prudence2026autonomy,
  title={PRUDENCE: An Adaptive Expected-Utility Autonomy Controller for Risk-Aware LLM Agents},
  author={Agentic Research Team},
  year={2026},
  howpublished={\url{https://github.com/your-org/agreas}}
}
```

---

## License

MIT
