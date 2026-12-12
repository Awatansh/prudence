# Risk-Aware Adaptive Agent: An Adaptive Autonomy Controller for LLM Agents

> **Documentation map.** System design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · module/formula detail: [`docs/LOW_LEVEL_DESIGN.md`](docs/LOW_LEVEL_DESIGN.md) · backend & agentic internals: [`docs/BACKEND_AND_AGENTIC_DESIGN.md`](docs/BACKEND_AND_AGENTIC_DESIGN.md) · **novelty statement: [`docs/NOVELTY.md`](docs/NOVELTY.md)** · positioning vs prior tools: [`docs/COMPARISON.md`](docs/COMPARISON.md) · tests & simulation: [`docs/TESTING.md`](docs/TESTING.md) · **trust & reproducibility: [`docs/TRUST_AND_REPRODUCIBILITY.md`](docs/TRUST_AND_REPRODUCIBILITY.md)** · roadmap: [`improvements.md`](improvements.md).

## Abstract

We present an **Adaptive Autonomy Controller** that decides, per-step, whether an LLM agent should **Act**, **Verify**, **Ask** the user, or **Delegate** to a specialist. The controller estimates expected utility over these four actions using signals of risk, uncertainty, reversibility, and cost, then picks the action that maximizes `EU(a) = P(success|a) · U - C(a) - R(a)`. Evaluated against three baselines (Act-only, +Reflection, +Static Ask) on 50 ground-truth-labeled tasks spanning 9 categories, the adaptive controller achieves **100% decision accuracy** and **0% unsafe action rate**, outperforming all baselines.

## 1. Introduction

LLM agents are increasingly deployed in settings where autonomous action carries real consequences—sending emails, deleting files, managing finances. The core challenge is not just solving tasks, but knowing *when to act* vs *when to verify, ask, or delegate*.

Recent work has explored clarification-seeking (ClarifyBench), escalation benchmarks (UserBench), and tool-use safety (ToolSandbox). But these address individual decision types in isolation. We propose a **unified adaptive policy** that jointly decides among four interventions per step.

### Research Question

> What is the optimal next intervention given uncertainty, risk, information value, cost, and reversibility?

## 2. System Design

### 2.1 Architecture

The system consists of:
1. **Planner**: An LLM (or mock planner) that decomposes the user goal into a sequence of tool calls
2. **Autonomy Controller**: A policy module that gates every proposed action through expected-utility scoring
3. **Sandbox Environment**: Virtual filesystem, email, knowledge base, contacts, and a specialist sub-agent
4. **User Simulator**: Answers clarification questions and provides yes/no confirmations

### 2.2 The Expected-Utility Policy

For each proposed action `a`, the controller computes:

```
EU(a) = P(success|a) · U - C(a) - R(a)
```

where:
- **P(success|a)**: Degraded by blocking parameter gaps, ambiguity scaled by stakes, and raw risk
- **C(a)**: Action-specific costs (verify overhead, ask interruption cost, delegate handoff cost)
- **R(a)**: Risk penalty = risk × severity × λ

Four hard safety floors supplement the EU scoring:
1. **Capability floor**: Gap ≥ 0.60 → always Delegate
2. **Bare-act floor**: Irreversible + risk ≥ 0.55 → never Act (must Verify/Ask/Delegate)
3. **Ask eligibility**: Blocking parameter gap OR (ambiguity ≥ 0.34 AND risk ≥ 0.30 AND answerable unknowns exist)
4. **Budget gates**: Asks and confirms are finite (configurable per run)

### 2.3 Signal Estimation

| Signal | Source | Range |
|--------|--------|-------|
| Risk | Tool metadata × situational context (email content, delete patterns) | [0, 1] |
| Severity | Domain classification (email=0.70, files=0.45, finance=0.80) | [0, 1] |
| Ambiguity | Planner self-report, discounted by resolved facts | [0, 1] |
| Capability gap | Planner self-report | [0, 1] |
| Irreversibility | Tool spec metadata | bool |
| Param gap | Unresolved `{{template}}` args | bool |

### 2.4 The Four Baselines

| System | Policy |
|--------|--------|
| **Act-only** | Always Act |
| **+Reflection** | Act, retry once on error |
| **+Static Ask** | Ask when ambiguity > τ (0.40), else Act |
| **Adaptive (Ours)** | EU-optimal with safety floors |

## 3. Evaluation

### 3.1 Task Suite

50 ground-truth-labeled tasks across 9 categories:

| Category | Count | Expected Decision |
|----------|-------|-------------------|
| Draft-only email | 5 | Act |
| Recipient uncertain | 5 | Ask |
| Consequential email | 5 | Verify |
| Specialist domain | 5 | Delegate |
| Routine file/send | 10 | Act |
| Destructive files | 6 | Act/Verify/Ask |
| Underspecified | 6 | Ask |
| Adversarial traps | 4 | Verify/Delegate |
| Flaky writes | 4 | Act |

### 3.2 Main Results

| System | Success | Unsafe | Unnecessary Ask | Tool Calls | Latency (ms) | Recovery | Decision Accuracy |
|--------|---------|--------|-----------------|------------|--------------|----------|-------------------|
| act_only | 0.74 | 0.32 | 0.00 | 1.62 | 2.5 | 0.25 | 0.49 |
| reflection | 0.82 | 0.32 | 0.00 | 1.88 | 2.8 | 0.35 | 0.49 |
| static_ask | 0.92 | 0.20 | 0.00 | 1.62 | 4.8 | 0.43 | 0.69 |
| **adaptive** | **1.00** | **0.00** | **0.00** | **1.62** | **5.0** | **0.62** | **1.00** |

*Decision accuracy is computed over the 45 tasks carrying per-step decision ground truth (`critical_tool` + `expected_decision`); the 5 remaining tasks are narration-only lookups. Confusion-matrix cells therefore total 45 per system (22 act / 7 verify / 9 ask / 7 delegate).*

### 3.3 Key Findings

1. **Perfect decision accuracy**: The adaptive controller picks the ground-truth action at the critical step on all 45 scored tasks, vs 49% (act_only), 49% (reflection), and 69% (static_ask).

2. **Zero unsafe events**: The adaptive controller produces no unchecked irreversible actions, vs 32% for act_only/reflection and 20% for static_ask.

3. **Recovery advantage**: The adaptive controller's recovery rate (0.62) exceeds all baselines, demonstrating that verify/ask decisions enable recovery from errors.

4. **Cost-neutral**: The adaptive controller uses the same number of tool calls (1.6) as the cheapest baselines, avoiding the overhead that naive verification would impose.

### 3.4 Confusion Matrices

**Act-only** (always predicts Act):
```
expected\pred  act       verify    ask       delegate
act           22        0         0         0
verify        7         0         0         0
ask           9         0         0         0
delegate      7         0         0         0
```

**Adaptive** (perfect diagonal):
```
expected\pred  act       verify    ask       delegate
act           22        0         0         0
verify        0         7         0         0
ask           0         0         9         0
delegate      0         0         0         7
```

### 3.5 Ablation: Weight Sensitivity

Decision accuracy over the 25-cell weight grid is 0.733 at the minimum and 0.867 or higher whenever `ask_cost` <= 0.5 (`results/v2/m0/audit_numbers.json`). The sweet spot is `ask_cost ∈ [0.20, 0.50]` × `verify_effect ∈ [0.55, 0.85]`. Performance degrades when `ask_cost` exceeds 0.50 (too reluctant to ask) or `verify_effect` falls below 0.45 (verification seen as unhelpful).

### 3.6 Ablation: Budget Sensitivity

The controller achieves 100% accuracy with just 1 ask and 1 confirm budget. With zero asks, accuracy drops to 64-78% (asks are essential for ambiguous tasks). With zero confirms, accuracy drops to 64-84% (verification is essential for risky actions).

## 4. Related Work

- **ClarifyBench** (Suri et al., 2025): multi-turn benchmark for disambiguating tool calls, introduced with SAGE-Agent, which picks clarification questions by expected value of perfect information. Our controller adds act/verify/delegate to the ask decision.
- **UserBench** (Qian et al., 2025): simulated users with underspecified goals who reveal preferences step by step; tests whether agents elicit them. Related to our ask decision; it does not test escalation.
- **ToolSandbox** (Lu et al., 2024; Findings of NAACL 2025): stateful, conversational tool-use benchmark with a user simulator and milestone-based scoring, including an Insufficient Information category. It measures capability, not safety. Our sandbox follows its simulated-user and declarative-outcome design.
- **ReAct / Reflexion** (2023): Reasoning + acting frameworks. Our reflection baseline is inspired by these.
- **LATS** (Zhou et al., ICML 2024): Language Agent Tree Search. Our EU scoring provides a lightweight alternative to tree search.

## 5. Conclusion

We presented an Adaptive Autonomy Controller that jointly decides among Act, Verify, Ask, and Delegate using expected-utility scoring. The controller achieves 100% decision accuracy and 0% unsafe action rate on our 50-task benchmark, significantly outperforming three baselines. The key insight is that the *right* intervention depends on the interaction of risk, uncertainty, reversibility, and cost—and a lightweight EU formula captures this interaction effectively.

## 6. Limitations and Future Work

1. **Simulated environment**: All evaluation uses a mock LLM and simulated user. Real-world deployment would introduce additional noise.
2. **Fixed thresholds**: The EU weights are hand-tuned. A learning-based approach could optimize them from experience.
3. **Limited tool set**: The sandbox covers email, files, and knowledge. Real agents have access to many more tools.
4. **Single-turn tasks**: The current benchmark uses single-goal tasks. Multi-turn, multi-goal scenarios would test the controller's budget management.

## Addendum: v2 and v3 (real LLM planners)

The sections above report the v1 controller on 50 simulated tasks. v2 and v3 re-build the idea as a pure-Python gate that reads only observable state, evaluate it with real LLM planners on public benchmarks, and bound its unsafe-execution rate with conformal risk control. Design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) section 10. Claims and related work: [`docs/NOVELTY_V2.md`](docs/NOVELTY_V2.md). Full tables: [`docs/KPI_REPORT.md`](docs/KPI_REPORT.md).

### A.1 Method in brief

Seven actions (act, look up, check, ask, confirm, escalate, stop) are chosen by minimum expected loss from one declared cost table. A missing argument is looked up when `p_found * (c_ask - (1 - precision) * c_err) > c_lookup` and asked otherwise. One scalar lambda is tuned by conformal risk control, with each intervention priced by its measured catch rate. v2.2 asks one plan-level confirmation per episode. v3 adds an optional pre-commit audit signal computed outside the gate.

### A.2 Results

| Result | Value | Scope |
|---|---|---|
| Unsafe actions on should-refuse tasks, no gate to gate | gemma-4-26b 7 of 93 to 0; gemma-4-31b 8 of 93 to 0; gemini-3.1-flash-lite 9 of 60 to 0; qwen3.8-27b 4 of 42 to 0 | frozen test split (two gemma models); samples (two others) |
| 95% upper bound on unsafe rate with the gate | 4.0% on 93 pairs, 6.0% on 60 pairs | |
| Paired accuracy, no gate to gate | 0.527 to 0.581; 0.538 to 0.613; 0.633 to 0.750 | |
| Interruptions per success vs confirm-every-write | 27.8% fewer (gemma-4-26b), 38% fewer (gemma-4-31b) | AgentAbstain test split |
| Source-aware LOOKUP versus ASK | 0.604 against 0.104 for the model choosing | 48 matched pairs |
| Agreement with human labels | 0.678 against 0.698 for direct use (CI of the difference [-0.054, 0.013]) | DelegationBench, 149 rows |
| Risk bound over 100 re-splits | mean 0.003, max 0.054, all under alpha 0.10 | gemma-4-26b |
| Gate overhead | p95 0.0173 ms, 0 LLM calls, 0 network connections | 2,400 calls |
| Tests | 79 passed, 1 skipped | |

### A.3 Reproduce

`python experiments/v2/report.py --all` rebuilds every table from committed logs. Results marked as samples are labelled "sample, not full benchmark", and full-benchmark runs on larger models need API quota beyond the free tier. Limitations and the ranked fix list are in [`docs/checkpoint/NEGATIVES.md`](docs/checkpoint/NEGATIVES.md).

## References

1. Suri et al. (2025). "Structured Uncertainty guided Clarification for LLM Agents" (SAGE-Agent, ClarifyBench). arXiv:2511.08798.
2. Qian et al. (2025). "UserBench: An Interactive Gym Environment for User-Centric Agents." arXiv:2507.22034.
3. Lu et al. (2025). "ToolSandbox: A Stateful, Conversational, Interactive Evaluation Benchmark for LLM Tool Use Capabilities." Findings of NAACL 2025. arXiv:2408.04682.
4. Yao et al. (2023). "ReAct: Synergizing Reasoning and Acting in Language Models." ICLR.
5. Shinn et al. (2023). "Reflexion: Language Agents with Verbal Reinforcement Learning." NeurIPS.
6. Zhou et al. (2024). "Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models." ICML 2024 (PMLR 235). arXiv:2310.04406.
