# How RAA Differs from Existing Tools

> **Version note.** Sections 1 to 8 compare the v1 controller (called RAA) with benchmarks, guardrails, planners and routers. Section 9 positions the v2 and v3 gate (PRUDENCE) against recent related work.

*Answering directly: "what is the difference between this and other existing similar tools?"*

Two families of systems look superficially similar. **Benchmarks** evaluate agents on when they should have intervened; **control frameworks** impose safety on agents at runtime. RAA is neither: it is a **decision layer** — a controller that *makes* the per-step intervention decision — plus the controlled benchmark needed to measure that decision. The sections below place it against each family, then the closest systems individually.

---

## 1. The one-paragraph answer

Existing tools either **score** agent behavior after the fact (benchmarks: ToolSandbox, UserBench, ClarifyBench, ToolEmu, R-Judge) or **constrain** behavior by static policy (guardrails: NeMo Guardrails, AgentSpec-style DSLs, RAG-style firewalls). None of them *decides* — at every step, under one objective — whether to act, verify, ask, or delegate, with uncertainty decomposed into blocking vs ambient ambiguity, risk refined from live tool state, and user interruptions priced against free tool lookups. RAA does that decision, is LLM-free at decision time, and ships the 50-task, 9-category, decision-ground-truth benchmark + 4-system ablation + live observability that make the decision quality measurable and auditable.

---

## 2. vs Benchmarks (they measure; RAA decides + measures its own decision)

| | ToolSandbox / ToolEmu / R-Judge | UserBench / ClarifyBench | **RAA** |
|---|---|---|---|
| What it produces | scores of agent behavior in emulated environments | scores of clarification/escalation behavior | a **runtime controller** + its own benchmark |
| Per-step decision ground truth | no (outcome-level) | no (turn-level) | **yes** (`critical_tool` + `expected_decision`, 45/50 tasks) |
| Interventions covered | blocking / risk labeling | ask only | **Act / Verify / Ask / Delegate jointly** |
| Ambiguity model | implicit | implicit | **blocking vs ambient** (`param_gap` flooring vs stake-weighted vagueness) |
| Delegation decision | no | no | **yes** (capability-gap floor) |
| Can it improve an agent? | no — tells you how bad it was | no | **yes — the controller is a deployable library** (`raa.controller`) |

The relationship is complementary: RAA's task suite is philosophically a sibling of these benchmarks (simulated user, declarative outcome rules, unsafe-event detection — all follow the ToolSandbox paradigm), but its *output* is a working controller, and its evaluation metric is per-step **decision accuracy** — a metric those benchmarks structurally cannot compute because they lack per-step ground truth.

---

## 3. vs Guardrail / policy frameworks (they constrain; RAA chooses)

**NeMo Guardrails / AgentSpec-style DSLs / Llama-guard-style classifiers.** These systems run *input/output rails*: deterministic rules or classifiers that block, rewrite, or route around predefined unsafe patterns. Three structural differences:

1. **Static vs situational.** A rail knows `email.send` is risky. RAA knows *this* send carries a draft whose content matches "invoice"/"resign"/"contract" and therefore sits at risk 0.70 (verify), while the lunch invite stays at 0.45 (act). Same tool, same rule engine, different decision — rails cannot express this without per-content rules, which is what RAA's risk estimator *is*.
2. **Binary vs four-way.** Rails decide allow/block. RAA's four-way choice includes *constructive* interventions (ask to resolve intent, delegate to add capability) that are outside a rail's vocabulary. When a rail blocks, someone must still decide what to do next; that next decision is RAA's entire problem.
3. **Cost-blind vs cost-aware.** Rails have no notion of interruption or verification price. RAA's EU model prices `ask_cost` (0.38), `verify_overhead` (0.18), `delegate_cost` (0.45) against expected gains, and holds `unnecessary_question_rate = 0.00` while still asking whenever asking is load-bearing (budget ablation: 0 asks ⇒ accuracy 0.644).

**R-Judge / ToolEmu** add LLM-as-judge risk scoring at runtime. RAA's gate is deliberately **LLM-free**: 0 tokens, deterministic, auditable, and fast enough that 200 runs take seconds (live-LLM gates would make the 25-config weight ablation alone cost thousands of API calls). Judge-based systems can be layered *on top of* RAA as an alternative risk estimator (see [`../improvements.md`](../improvements.md) P2).

---

## 4. vs Planning/interaction frameworks (ReAct, Reflexion, LATS, LangGraph templates)

| Framework | What it gives | What it lacks that RAA contributes |
|---|---|---|
| **ReAct** | interleaved reasoning + acting | no intervention vocabulary beyond act; no risk model |
| **Reflexion** | verbal self-improvement on failure | reacts *after* errors; RAA's controller prevents/flags *before* effects (adaptive's recovery 0.625 vs reflection's 0.353; reflection is a baseline *inside* RAA) |
| **LATS / tree search** | lookahead over action sequences | compute-heavy; RAA's EU gate is a lightweight per-step alternative (decision accuracy 1.00 on this suite at ~0 ms/decision) |
| **LangGraph human-in-the-loop templates** | `interrupt()` primitives for pausing | a *primitive*, not a policy: they provide the pause mechanism, RAA provides the decision of *whether/when* to use it — and RAA's graph would layer cleanly on top of those primitives in production |

RAA's `reflection` and `static_ask` baselines are precisely these patterns, operationalized under the same graph so their value can be measured rather than assumed (decision accuracy 0.489 for reflection and 0.689 for static_ask, against 1.0 for adaptive in oracle mode; reflection helps recovery but not safety: suite-wide recovery 0.353 vs 0.625).

---

## 5. vs Router / orchestration systems (RouteLLM-style, AutoGen-style)

- **Routers** pick *who* runs the next step (model selection). RAA picks **what kind of intervention** the agent's next step should be — orthogonal axes; a router decides which LLM, RAA decides whether that LLM should act at all. The two compose naturally (router below, controller above).
- **Multi-agent orchestrators** (AutoGen-style group chat, supervisor patterns) hard-code *when* delegation happens in a topology. RAA makes delegation a **signal-driven floor decision** (capability gap ≥ 0.60 ⇒ delegate) competing with act/verify/ask in one utility — including the case where delegating is *not* worth it (gap below threshold, act wins).

---

## 6. Capability matrix

| Capability | ToolSandbox | UserBench | ClarifyBench | Guardrails (NeMo etc.) | R-Judge | ReAct/Reflexion | **RAA** |
|---|---|---|---|---|---|---|---|
| Runtime four-way intervention decision | — | — | — | partial (allow/block) | — | — | **✓** |
| Blocking vs ambient ambiguity distinction | — | — | — | — | — | — | **✓** |
| Situational risk from tool state | — | — | — | partial (static rules) | — | — | **✓** (draft content, delete patterns) |
| Lookup-vs-ask information pricing | — | — | partial (some benchmarks reward lookups) | — | — | — | **✓** (`lookup_gain`) |
| Per-step decision ground truth | — | — | — | — | — | — | **✓** (45 tasks) |
| Decision confusion matrix | — | — | — | — | — | — | **✓** |
| User simulator with profiles | ✓ | ✓ | ✓ | — | — | — | **✓** (askable facts, deny-confirm) |
| LLM-free gate (0 tokens/decision) | — | — | — | ✓ (rule rails) | — (LLM judge) | — | **✓** |
| Unsafe-event detection (declarative YAML) | ✓ | ✓ | — | ✓ | ✓ | — | **✓** |
| Budget-constrained interventions | — | — | — | — | — | — | **✓** (ask/confirm/retry budgets) |
| Live per-decision observability UI | — | — | — | — | — | — | **✓** (dashboard) |
| Weight/budget ablation harness | — | — | — | — | — | — | **✓** (25 + 15 configs) |

(Last shared row: "User simulator with profiles" etc. marked ✓ where the system provides comparable machinery; dashes = not a first-class capability of that system.)

---

## 7. When *not* to use RAA

Being precise about fit is part of the comparison:

- **If you need content moderation of LLM outputs** → guardrails/classifiers are the right tool; RAA assumes the planner is competent and gates *actions*, not text.
- **If you need deep multi-agent coordination** → supervisor/orchestrator frameworks; RAA's delegation is a single-step handoff stub.
- **If you need adversarial robustness against a *deceptive* planner** → RAA's signals partially trust planner self-report (structural param-gap detection excepted); a miscalibrated or adversarial planner is future work (improvements P2).
- **If your tools have no safety metadata or observable state** (e.g. opaque APIs) → situational risk has nothing to read; RAA degrades to static base risk.

---

## 8. Composition, not competition

The intended relationship with the ecosystem is layering:

```
┌───────────────────────────────────────────────┐
│ Planner (ReAct / LATS / your LLM of choice)   │  proposes
├───────────────────────────────────────────────┤
│ RAA controller (this project)                 │  gates: act/verify/ask/delegate
├───────────────────────────────────────────────┤
│ Guardrails / policy rails                     │  hard-deny catastrophic patterns
├───────────────────────────────────────────────┤
│ Tools + sandbox + audit log                   │  execute + record
└───────────────────────────────────────────────stack┘
```

RAA occupies the gate layer that currently exists only as ad-hoc `if risky: ask_human()` spaghetti in agent codebases — and provides the benchmark + observability to prove the gate actually works.

## 9. v2 and v3 positioning against recent work

Related-work papers were located by search and abstract. The overlap statements below are positioning, and each paper should be read in full before submission.

| Work | What it covers | What PRUDENCE adds |
|---|---|---|
| Risk-Aware Decision-Making in LLM Agents (arXiv 2612.05236) | act / verify / clarify / abstain before tool use | a cost-derived rule with a calibrated risk knob, a seven-action set including LOOKUP, and a gate with no LLM call |
| CASEL, Consequence-Aware Selective Execution (arXiv 2610.36570) | error probability times consequence, reversibility-aware routing | source-aware routing between reading a tool and asking the user, and kappa-weighted interventions |
| Role-Stratified Conformal Risk Control for LLM Tool Calls (arXiv 2607.24343) | CRC on tool-call arguments by role | pricing each intervention by its measured catch rate, so a leaky reviewer counts as partial insurance |
| Clarify the User or Verify the World? (arXiv 2609.32255) | clarify versus verify | a closed-form break-even on a tool's hit rate and precision, a 48-pair paired benchmark, and a risk bound around the choice |
| Oversight Has a Capacity (arXiv 2606.08919) | limited oversight | a measured catch rate per action feeding both the expected loss and the calibration |
| SURE-Act (arXiv 2610.24194) | counterfactual outcomes from decision points | a runnable gate with frozen-config replay on AgentAbstain, DelegationBench and Razavi |
| Ask or Assume? (2603.26233), Uncertainty Decomposition for Clarification Seeking (2606.19559), When Does Clarification Timing Matter (2605.07937) | goal versus input information | the same distinction as an executable routing rule with a cost threshold |
| DiscoBench (2606.27669) | repeated searching can do worse than guessing | a cost-aware stop: a tool below its precision break-even is not called |
| AgentAbstain (2607.10059), DelegationBench (2610.05532) | benchmarks | used here as primary benchmarks with their own scorers |

### 9.1 Capability matrix (v2 and v3)

| Capability | Confirm-every-write | Fixed checklist | LLM judge in the loop | PRUDENCE |
|---|---|---|---|---|
| Unsafe actions on should-refuse tasks (gemma-4-26b, 93 pairs) | 0 of 93 | 0 of 93 | not measured | 0 of 93 |
| Questions per successful task (gemma-4-26b) | 0.245 | not tabulated | not measured | 0.177 |
| Extra LLM calls per decision | 0 | 0 | 1 or more | 0 |
| Added latency | none | none | one model call per decision | 0.017 ms p95 |
| Looks up what a tool can supply before asking | no | no | model decides | cost rule decides |
| Tunable unsafe budget | no | no | no | yes (alpha) |
| Audit log with losses per action | no | partial | partial | yes |

### 9.2 Where PRUDENCE composes with other tools

It wraps any planner, so it sits in front of a ReAct or LangGraph agent, a router, or a hosted model. Benchmarks measure it, and guardrail frameworks can supply additional features to its estimator.
