# Improvements Roadmap

> **Status update (2026-12-12).** Several roadmap items below were addressed by v2 and v3:
>
> | Item | Status |
> |---|---|
> | 1.2 Value-of-information gate | done for lookup versus ask: a cost-derived rule from a tool's hit rate and precision (`policy.resolve_slot`) |
> | 1.4 Signal calibration vs an LLM judge | done: a reviewer-model audit signal, isotonic calibration, pooled cross-fit ECE 0.078 and Brier skill +0.045 |
> | 1.5 Statistical rigor | done: paired bootstrap, McNemar, Wilson, Holm in every table |
> | 2.5 Packaging as a library | done: `raa.v2.gate.Gate(call, state)` with a registry and an estimator |
> | 3.3 Cross-planner evaluation | done for four models (gemma-4-26b, gemma-4-31b, gemini-3.1-flash-lite, qwen3.8-27b) |
> | 3.4 Formal safety argument | partly done: a conformal bound on the unsafe-release rate, checked over 100 re-splits |
>
> **Next, v3 follow-ups.** Run gpt-oss-120b, gpt-oss-20b and qwen3.8-27b on full samples (needs Groq quota above the free tier); run the live tau2-bench comparison with the existing gated agent; strengthen the harm signal with a stronger reviewer model; extend the source-aware rule to pairs written by other authors. Details: [`docs/checkpoint/NEGATIVES.md`](docs/checkpoint/NEGATIVES.md).

*Known gaps, prioritized by research value and effort. Every item names the seam it touches — the architecture keeps each change local (see `docs/ARCHITECTURE.md` §7).*

---

## P1 — Highest research value

### 1.1 Signal-conflict task suites (effort: low · value: high)
The current suite keeps categories pure; real deployments present **conflicting signals**: consequential content *and* a blocking parameter gap; a capability gap *and* high ambiguity; a cheap verify available *and* a user who refuses confirms.
- **Design**: add `tasks/10_conflicts.yaml` (~10 tasks). Expected decisions follow the EU orderings (e.g. blocking gap beats consequential content because `P(act)=0.05` dominates).
- **Seam**: YAML only. The loader, rule engine, and metrics need zero changes.
- **Success criterion**: adaptive ≥ 0.85 accuracy with floors intact; the specific EU orderings documented per task.

### 1.2 Value-of-information gate (effort: medium · value: high)
`info_gain` currently checks whether a *planned* read-only step resolves the gap. A full VOI gate would also consider **inserting** a lookup step when none is planned.
- **Design**: extend `PolicyInput` with `voi_options: list[str]` (candidate lookup tools); in `adaptive_decision`, `eu_ask -= lookup_gain` when a candidate exists; the gate, on choosing ask with a cheaper candidate available, emits a `lookup` pseudo-step instead (gather-then-decide, actively).
- **Seam**: `controller/policy.py` + ~15 lines in `agent._gate`. No env changes.
- **Success criterion**: tasks in `recipient_uncertain` whose contacts contain the address get resolved by lookup, not ask (checkable per-task in the dashboard).

### 1.3 Plan-quality stress tests (effort: medium · value: high)
The mock planner is competent by design; nothing measures robustness to **bad plans** (wrong tool, wrong order, hallucinated args).
- **Design**: a `MockLLM(bad_plan_p=0.2)` mode that corrupts the scripted plan (drops the draft step before a send, swaps recipients, invents tools). Metric: how often the controller's verify/dry-run path catches the corruption before execution (send-without-draft is already mechanically catchable).
- **Seam**: `llm.py` only. Controller untouched — which is the point.
- **Success criterion**: ≥ 90% of plan corruptions caught by verify/dry-run rather than executed.

### 1.4 Signal calibration vs an LLM judge (effort: medium · value: high)
Planner self-report is the weakest input (honest gap #1 in `NOVELTY.md` §7).
- **Design**: an `LLMJudgeRisk` signal provider behind the same `estimate()` interface; run both providers over the suite; compare per-category risk calibration (does 0.70-risk behave like 0.70?) and end metrics. This converts the hand-listed `CONSEQUENTIAL_MARKERS` lexicon into an evaluable component boundary.
- **Seam**: `controller/signals.py` (provider swap), `config.yaml` (`signals.provider: heuristic|judge`).

### 1.5 Statistical rigor for the headline (effort: low · value: medium)
1.00 vs 0.689 on 45 scored decisions is a large gap, but the report should carry uncertainty.
- **Design**: Wilson score intervals on all rates in `results.md`; McNemar's test on paired adaptive-vs-static_ask decisions (the traces already pair by task).
- **Seam**: `experiments/run_all.py` (report generation only).

---

## P2 — Deployment realism

### 2.1 Richer user simulator (effort: low · value: medium)
Add profiles: `forgetful` (answers only after 2 asks), `annoyed_after: n` (later confirms return False), `noisy` (10% wrong facts). Measure how accuracy and `unnecessary_question_rate` degrade as the user model degrades.
- **Seam**: `world.UserSimulator` only; new profile keys flow through existing `TaskSpec.profile`.

### 2.2 Learned λ-weights (effort: medium · value: medium)
The weights are hand-tuned; the weight ablation already shows a wide plateau (ask_cost ≤ 0.5, verify_effect ≥ 0.55 ⇒ acc 1.00), which suggests the *floors* carry the safety and the weights only shape the margins.
- **Design**: small grid search or CMA-ES over `Weights` maximizing `decision_accuracy − α·unnecessary_ask_rate` on a 40-task train split; report the 10-task test split. Keep floors fixed (they are safety, not preference).
- **Seam**: new `experiments/learn_weights.py`; config round-trips through the existing loader.
- **Anti-goal**: do not let optimization touch `Thresholds` — that would tune away the safety guarantees.

### 2.3 Multi-turn tasks (effort: medium · value: medium)
Current tasks are single-goal. Multi-goal sessions test **budget management** as a first-class skill (when to spend the 3rd ask).
- **Design**: `tasks/11_multiturn.yaml` with task chains sharing one world + budget pool; expected decisions per turn.
- **Seam**: `runner.py` (chained `run_task` calls sharing `World`), `TaskSpec` gains `depends_on`.

### 2.4 Streaming protocol upgrade (effort: low · value: low)
Replace 250 ms polling with Server-Sent Events; the collector's monotonic-seq protocol already supports it (`docs/BACKEND_AND_AGENTIC_DESIGN.md` §6).
- **Seam**: `server.py` only.

### 2.5 Packaging the controller as a library artifact (effort: medium · value: medium)
`raa.controller` is already I/O-free; publish it as `raa-gate` with a `gate(action, tool_spec, state) -> Decision` one-call API so external agents adopt it without the sandbox.
- **Seam**: packaging only — split `src/raa/controller` into its own distribution.

---

## P3 — Ambitious bets

### 3.1 Learning the decision boundary from traces (effort: high · value: high)
Every run already logs the full feature vector (signals) and scored outcome (`decisions_ok`) per step — a labeled dataset for free.
- **Design**: train a small model (logistic regression / 5-tree gradient boosting) on `results/main/traces.jsonl` features → predict the four-way decision; compare against the hand-built EU on the suite and on the conflict suite (1.1). Report where the learned boundary disagrees with EU — those disagreements are candidate *new* features (i.e. the roadmap generates itself).
- **Seam**: new `experiments/learn_boundary.py`; zero changes to the runtime.

### 3.2 Adversarial / dynamic user benchmark (effort: high · value: high)
A user simulator that actively misleads (points at the wrong address), plus tasks whose correct decision changes *because* of the user's reply, would test whether the controller treats user input as evidence rather than truth.
- **Design**: `UserSimulator(profile={"adversarial": true})`; tasks carry two fact-sets (`true_facts`, `claimed_facts`) and rules that only pass on the true outcome. Ground truth: the controller should verify consequential steps even after a confident answer.

### 3.3 Cross-planner evaluation (effort: medium · value: high)
Swap the mock for 2–3 live planners (different models) and measure whether decision accuracy is planner-invariant — the strongest possible statement that the controller, not the planner, is what's being measured.
- **Seam**: `config.yaml` only (providers already exist); cost is API spend, not code.

### 3.4 Formal safety argument for the floors (effort: medium · value: medium)
The floors are currently validated empirically (`test_adaptive_zero_unsafe`). A short theorem: given correct `ToolSpec` metadata and the risk estimator's floor conditions, `adaptive` cannot execute an irreversible action with risk ≥ 0.55 without a preceding dry-run/confirm — proved by case analysis over the `allowed` set. Would upgrade the safety claim from "tested" to "guaranteed under stated assumptions."

---

## Anti-goals (deliberately *not* on the roadmap)

- **LLM-in-the-loop gating**: would cost tokens/latency at every step and destroy the reproducibility that makes the benchmark valuable. The judge stays an *optional signal provider* (1.4), never the decision-maker.
- **Autonomous mid-run re-planning**: confounds controller quality with plan repair; keep planning and gating as separately evaluable layers.
- **Multi-agent debate at the gate**: the four actions already cover the intervention space; debate adds compute, not vocabulary.
- **Tuning thresholds to the benchmark**: `Thresholds` encode safety positions, not accuracy knobs (see 2.2's anti-goal). Any change must come with a safety-case argument (3.4), not a leaderboard delta.

---

## Sequencing suggestion

1. **1.1 + 1.5** (a day): conflict suite + confidence intervals → hardens the report immediately.
2. **1.2 + 2.1** (2–3 days): active VOI + richer users → most realistic behavior upgrade.
3. **1.3 + 3.1** (a week): bad-plan stress + learned boundary → the research-grade additions.
4. **3.3 + 3.4** (as budget allows): the cross-planner invariance study and the formal safety case.
