> v1 document. The v2 claims and their evidence status are in [NOVELTY_V2.md](NOVELTY_V2.md); the v1 four-way gate is not claimed as new there.

# Novelty: What Is New Here, Claim by Claim

*This document states the research contribution precisely, maps every claim to the code that implements it and the experiment that supports it — and is equally explicit about what is **not** novel.*

**One-sentence contribution.** RAA is a **unified, LLM-free, expected-utility controller** that selects among four distinct interventions (Act / Verify / Ask / Delegate) at *every* step of an agent plan — with an ambiguity model that distinguishes *blocking* from *ambient* uncertainty and an information-value rule that prices user interruptions against free tool lookups — and it ships with a controlled 50-task benchmark, four-policy ablation, and live decision-level observability that together make the decision quality measurable.

---

## 1. Why a novelty statement is needed

It is easy to dismiss this project as "an agent that sometimes asks the user." That would misread it. Individual ingredients exist in prior work; the contribution is (a) **which** ingredients and (b) **the joint decision problem** they solve, which no surveyed system treats as a first-class, per-step, four-way choice under one utility. Sections 2–5 state the claims; §6 lists what is *not* new; §7 states the honest gaps.

---

## 2. Claim 1 — The four-way intervention is a *joint* per-step decision, not separate features

**Claim.** Prior systems handle one intervention each: clarification benchmarks test *asking*; guardrails test *blocking/verifying*; routing systems test *delegating*. RAA formulates **Act vs Verify vs Ask vs Delegate as one expected-utility argmax subject to hard safety floors**, taken at *every* step of *every* plan.

**Where it lives in code.**
- `controller/policy.py → eu_scores()` — the four utilities computed from one shared signal record.
- `controller/policy.py → adaptive_decision()` — floors 1–4 wrapping the argmax.
- `agent.py → _gate()` — the decision is taken per step, before any effect.

**Why it matters.** The four interventions are *substitutes and complements*: choosing when to verify changes when asking is worth it (verify reduces risk but not ambiguity; ask resolves ambiguity but not risk). Systems that implement these separately cannot express trade-offs like "this send is consequential but unambiguous ⇒ verify rather than ask," which is exactly the confusion `static_ask` exhibits (it asks on consequential-email tasks and *never* verifies: 7 of 7 verify-truth decisions missed, vs a perfect diagonal for adaptive — see `REPORT.md` §3.4).

**Evidence.** Main experiment: adaptive 1.00 decision accuracy / 0.00 unsafe vs 0.489 / 0.32 (act_only), 0.689 / 0.20 (static_ask), with identical tool-call cost (1.62/task). Confusion matrices in `results/results.md`.

---

## 3. Claim 2 — Blocking vs ambient ambiguity (the ambiguity model)

**Claim.** Treating ambiguity as one scalar breaks autonomy controllers in one of two directions: ask-dominance (interrupt on any vagueness) or unsafe guessing. The fix is a **two-type model**:

- **Blocking ambiguity** — a *required parameter* is unresolved (`{{recipient}}` cannot be filled). `P(success|act)` is floored at 0.05: acting is near-hopeless, so asking is almost always worth the interruption cost.
- **Ambient ambiguity** — the goal is vaguely worded but *executable*. Its cost is weighted by the **stakes** of the action (`ambiguity · (0.4 + 0.6·severity)`): low-stakes vague tasks tolerate ambiguity and act; high-stakes ones ask.

**Where it lives in code.**
- `plan.py → unresolved_params()` — detects blocking gaps in template args.
- `controller/signals.py → Signals.param_gap` — carries the distinction into the policy.
- `controller/policy.py → success_probability()` — `if sig.param_gap: return 0.05`; the `0.4 + 0.6·severity` stake-weighting term otherwise.
- `controller/policy.py → adaptive_decision()` — ask-eligibility: `param_gap or (ambiguity ≥ 0.34 ∧ risk ≥ 0.30 ∧ askable)`.

**Why it matters.** This single distinction is what lets one policy produce all four correct behaviors on the deck's four canonical email situations — routine send ⇒ Act, consequential send ⇒ Verify, unknown recipient ⇒ Ask, specialist request ⇒ Delegate — without category-specific rules. The `underspecified` category (6 tasks: "save this in the usual place", "tell them the launch moved") is *ambient* vagueness at real stakes ⇒ ask; the `routine` category (10 tasks) is low-stakes ⇒ act; the `recipient_uncertain` category is *blocking* ⇒ ask. One formula, three categories, zero task-specific logic.

**Evidence.** Budget ablation (`results/ablation/budget_ablation.csv`): with the ask budget set to 0, decision accuracy collapses to 0.644 (confirm budget 0) — the model *needs* to ask exactly where blocking/eligible ambiguity exists, and nowhere else: `unnecessary_question_rate = 0.00` at full budget.

---

## 4. Claim 3 — Information value of lookups: never interrupt a user for something a tool can answer

**Claim.** A user question and a read-only tool lookup can resolve the *same* unknown. An autonomy controller that interrupts the user when a free lookup would answer is mispricing information. RAA adds a **gather-then-decide rule**: when a queued or later plan step is a read-only lookup (`contacts.lookup, kb.search, kb.read, fs.list, fs.find_duplicates`), the ask utility is penalized by `lookup_gain (0.50)`, so the agent spends the free information first.

**Where it lives in code.**
- `controller/signals.py → READONLY_LOOKUP_TOOLS`.
- `agent.py → _plan_resolves_missing()` — inspects remaining plan steps for a lookup answering the same gap → `PolicyInput.info_gain`.
- `controller/policy.py → eu_scores()` — `if info_gain: eu_ask -= w.lookup_gain`.
- Execution-side rule: `agent.py _execute_pending` adds only the lookup tool's own output to the context. (Before M1 it merged `task.askable_facts`, a label leak; see docs/AUDIT.md row 3.)

**Why it matters.** This is the decision-theoretic version of "check before you ask," and it is *shared with the static_ask baseline* (`static_ask_decision` also honors `info_gain`) — deliberately, so the baseline comparison is not strawmanned: static_ask loses on τ-threshold reasoning, not because adaptive has a private trick. It also prevents a real failure mode observed during development: ask-loops on tasks where the contact book or KB held the answer.

**Evidence.** `email_unknown_recipient_04` ("find it and send an apology") has ground truth **act** — the lookup is in the plan — while `email_unknown_recipient_01..03, 05` have ground truth **ask** (no lookup can resolve). Adaptive scores both correctly; static_ask asks on all of them (per-task glyphs in the dashboard's Tasks tab).

---

## 5. Claim 4 — Situational risk: the same tool call is not the same risk

**Claim.** Static tool risk tables (delete = dangerous, send = medium) cannot separate "send a lunch invite" from "send a resignation letter." RAA refines risk **from live tool state at gate time**: the email ledger is inspected for the actual draft content (13 consequential markers), delete targets are classified (exact file vs wildcard pattern vs missing path), and unknown tools get maximally cautious defaults.

**Where it lives in code.**
- `controller/signals.py → _email_send_risk()` (draft-content markers, `UNKNOWN_CONTENT_BONUS` for no-draft sends), `_delete_risk()` (wildcard/missing-target), `BASE_RISK`, `CONSEQUENTIAL_MARKERS`.
- `tools/sandbox.py → EmailTool` draft-then-send ledger — the structural enabler: sending *requires* a prior draft, which gives both the risk estimator something to read and Verify something mechanical to dry-run.

**Why it matters.** This is what makes Verify *earned* rather than reflexive: routine sends stay at base risk 0.45 (⇒ act, no overhead), consequential content at 0.70 (⇒ above the 0.55 floor ⇒ verify). Without it, the controller must either verify every send (cost explosion) or none (unsafe). The same logic underlies the destructive-files category: `files_delete_single_*` (explicit file ⇒ act) vs `files_delete_wildcard_01` (folder wildcard ⇒ verify) vs `files_delete_ambiguous_01` ("delete the extra copies lying around" ⇒ ask).

**Evidence.** All 5 consequential-email tasks and the wildcard delete land on verify with correct dry-run behavior (trace viewer shows the dry-run reasons verbatim, e.g. `"pattern matches 3 file(s)"`); all 5 draft-only and 10 routine tasks stay on act with zero overhead (tool_calls 1.62/task, identical to act_only).

---

## 6. What is explicitly **not** claimed as novel

| Ingredient | Prior art | Status in RAA |
|---|---|---|
| Expected-utility action selection | Classical decision theory; economics of interruptions (attention cost of queries, e.g. horvitz-style decision-theoretic control) | Applied to the four-way agent-intervention problem; the *formula structure* (which term catches what) is the contribution, not EU itself |
| Ask-when-uncertain | ClarifyBench; active learning; mixed-initiative interaction | RAA's contribution is *when asking is wrong* (lookup-available, ambient-low-stakes) as much as when it is right |
| Verification / dry-runs | Guardrail frameworks (NeMo Guardrails, R-Judge-style evaluation), ToolEmu's emulated risk | RAA's dry-runs are mechanical (draft re-read, glob preview) and two-phase; no LLM judge in the loop |
| Delegation to specialists | Router/classifier architectures | Handled as one branch of the same utility with a capability-gap floor; no learned router |
| Reflection / retry | Reflexion | Present *as a baseline* to quantify its value (recovery 0.353 vs 0.625); not claimed |
| Sandbox benchmarking | ToolSandbox, ToolEmu, UserBench | RAA's sandbox is smaller and purpose-built; the novelty is the *per-step decision ground truth* (`critical_tool` + `expected_decision`), which those benchmarks do not label |
| LangGraph, Flask, YAML config | Off-the-shelf | Engineering, not research |

## 7. Honest gaps (why this is a research prototype)

1. **Signals partially rest on planner self-report.** Ambiguity/capability-gap come from the planner's JSON. A real planner can be miscalibrated; the blocking/param-gap half is *structural* (detected from unresolved templates — no self-report needed), but the ambient half inherits self-report noise. Mitigation path in [`../improvements.md`](../improvements.md) (P2: signal calibration).
2. **Risk markers are hand-listed.** 13 consequential-content markers are lexicon-based. Fine for a controlled benchmark; a deployed system would learn them.
3. **One-step lookahead only.** `info_gain` inspects the *remaining plan*, not hypothetical lookup insertions; a full VOI computation would search over information-gathering actions (improvements P1).
4. **The user simulator is scripted.** Necessary/unnecessary ask labels are decided by the agent at decision time against run context — honest but simple; no noisy, forgetful, or annoyed users yet (improvements P2).
5. **Mock planner is competent by design.** This isolates controller quality (the variable under study) but means the benchmark does not yet measure robustness to *bad plans* — the "garbage plan in" half of the problem (improvements P1: plan-quality stress tests).
6. **Perfect 1.00/0.00 headline must be read correctly.** It is a statement about the 50-task suite's coverage, not a general guarantee: the suite was designed so that the intended decision is recoverable from the signals; adversarial suites where signals conflict (consequential *and* blocking, gap *and* ambiguity) would stress the EU trade-off harder — see improvements P1 (conflict suites).

---

## 8. Falsifiable summary

If the four-way EU controller with the blocking/ambient split and lookup pricing were *not* doing real work, then:

1. Removing the floors (act allowed on irreversible-high-risk) would push adaptive's unsafe rate toward the baselines' 0.20–0.32 — **test `test_adaptive_blocks_bare_act_on_high_risk`** pins the floor.
2. Removing the split (single scalar ambiguity, no param-gap floor) would either destroy accuracy on `recipient_uncertain`/`underspecified` (under-asking) or blow up `unnecessary_question_rate` on `routine` (over-asking) — the weight ablation's ask_cost axis shows the ask-eligibility margin is what holds accuracy at 1.00 for ask_cost ≤ 0.50.
3. Removing lookup pricing would flip `email_unknown_recipient_04`-type tasks from act to ask — a per-task regression the dashboard makes visible instantly.

Each is runnable today via config/ablation settings — the claims are engineered to be breakable, not asserted.

## 9. v2 and v3 summary

The v2 and v3 gate extends this document's idea in three directions. Full claims, evidence and related work are in [`NOVELTY_V2.md`](NOVELTY_V2.md).

1. **Cost-derived LOOKUP versus ASK from a tool's measured hit rate and precision.** On 48 matched pairs the source-aware rule scores 0.604 against 0.104 for the model choosing for itself (difference 0.500, CI [0.333, 0.667]).
2. **Risk control that prices each intervention by its measured catch rate.** The unsafe rate is tracked with conformal risk control: 100 re-splits give mean 0.003 and maximum 0.054 at alpha 0.10.
3. **A safety adapter evaluated across models.** The same gate takes unsafe actions on should-refuse tasks to 0 on gemma-4-26b (0 of 93), gemma-4-31b (0 of 93), a 60-pair sample of gemini-3.1-flash-lite (0 of 60) and 42 pairs of qwen3.8-27b (0 of 42), with the gate making no LLM call at 0.017 ms p95.

What the project found about itself is part of the contribution: the v1 controller could read task labels, the audit removed that, and a permanent invariance test guards it.
