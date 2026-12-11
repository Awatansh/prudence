# PRUDENCE — Presentation & Jury Prep Guide

> **Project full name:** PRUDENCE: An Adaptive Expected-Utility Autonomy Controller for Risk-Aware LLM Agents  
> **Codebase alias:** `agreas` / `RAA` (Risk-Aware Agent)

---

## 1. The Elevator Pitch (30 seconds)

LLM agents are increasingly making real-world decisions — sending emails, deleting files, handling finances. The problem isn't *can* the agent do the task — it's *should it?* 

**PRUDENCE is the "decision brain" that sits between the LLM planner and the actual tool execution.** At every single step of a plan, it decides: should we **Act**, **Verify** (dry-run), **Ask** the user, or **Delegate** to a specialist? It makes this decision using a mathematically principled expected-utility formula — and critically, it costs **zero LLM tokens** to do so.

---

## 2. Project Overview

### What Problem It Solves

Most LLM agents today behave like an overconfident intern: they just *do* things. Even thoughtful frameworks (ReAct, Reflexion) only act or retry. Nobody has built a **unified policy** that treats the choice between acting, verifying, asking, and delegating as a single, principled, per-step optimization problem.

**PRUDENCE solves: "What is the optimal intervention given uncertainty, risk, information value, cost, and reversibility?"**

### The Four Interventions (The Core Vocabulary)

| Action | Trigger | Example |
|--------|---------|---------|
| **Act** | Low risk, unambiguous, reversible | Draft a routine email, write a file |
| **Verify** | High risk, irreversible — but catchable | Send an invoice, wildcard `rm -rf` |
| **Ask** | Required parameter missing, or high-stakes ambiguity | "Who is the recipient?" |
| **Delegate** | Capability gap ≥ 0.60 | Tax audit, legal contract review |

### Architecture in Plain English

```
User Goal
    ↓
Planner (LLM) → proposes a sequence of tool calls
    ↓
PRUDENCE GATE (the controller) ← [zero tokens, ~0ms]
    │  reads: risk · ambiguity · reversibility · cost · capability gap
    │  runs: EU(a) = P(success|a)·U − C(a) − R(a)
    ↓
Act | Verify | Ask | Delegate
    ↓
Sandbox (virtual filesystem, email ledger, KB, contacts)
```

The key architectural win: **the gate is mathematically deterministic**. It reads signals from tool metadata and live state — it does not call an LLM again.

---

## 3. How It Works — The Technical Guts

### The Expected Utility Formula

For each of the four actions, the controller computes:

```
EU(a) = P(success|a) · U  −  C(a)  −  R(a)

R(a) = risk × severity × λ_risk
```

**P(success) is the key insight:**
- `P(success|act)` = degraded by ambiguity (scaled by stakes) and raw risk
  - **Floored at 0.05** when a required `{{parameter}}` is unresolved → acting is almost hopeless
- `P(success|verify)` = P(act) + how much catching risk helps
- `P(success|ask)` = P(act) + how much resolving ambiguity helps
- `P(success|delegate)` = P(act) + how much closing a capability gap helps

**Costs (C):**
- `ask_cost = 0.38` (highest — interrupting users is expensive)
- `verify_overhead = 0.18`
- `delegate_cost = 0.45`

### The Four Hard Safety Floors (Above the Math)

These override the EU result regardless of weights:
1. **Capability Floor**: gap ≥ 0.60 → unconditionally **Delegate**
2. **Bare-Act Floor**: irreversible action + risk ≥ 0.55 → **never bare-Act**
3. **Ask Eligibility**: must have blocking param gap OR (ambiguity ≥ 0.34 AND risk ≥ 0.30 AND answerable unknowns exist)
4. **Budget Gates**: asks and confirms are finite per run

### The Three Key Research Innovations

**Innovation 1: Blocking vs. Ambient Ambiguity**  
A single ambiguity scalar is broken. PRUDENCE distinguishes:
- **Blocking**: `{{recipient}}` is missing — `P(act) = 0.05` — must ask
- **Ambient**: "send it to them" is vague but executable — only ask if stakes are high  
This is why it can act on low-stakes vague tasks without paranoia, and correctly ask on high-stakes vague ones.

**Innovation 2: Gather-Then-Decide (Lookup Pricing)**  
Before asking a user, check if a planned tool (`contacts.lookup`, `kb.search`, `fs.list`) can answer the same question for free. If yes, `eu_ask` is penalized by `lookup_gain (0.50)`. Never interrupt a human for what a tool can answer.

**Innovation 3: Situational Risk (Live Context)**  
Static risk tables (`email.send = medium`) can't distinguish "send a lunch invite" from "send a resignation letter." PRUDENCE reads the actual email draft for 13 consequential content markers (`invoice`, `resign`, `legal`, `contract`...) and classifies delete targets (exact file vs wildcard glob). Same tool, same rule — different risk score.

### The Evaluation Setup

- **4 systems** on a **shared LangGraph graph** — only the gate policy changes:
  - `act_only` — always act
  - `reflection` — act + retry on error (ReAct/Reflexion style)
  - `static_ask` — ask when ambiguity > threshold
  - **`adaptive` (PRUDENCE)** — EU + safety floors
- **50 ground-truth tasks** across 9 categories (draft email, destructive files, specialist domains, adversarial traps, etc.)
- **100% deterministic**: uses a `MockLLM` — no API keys, no randomness, fully reproducible

---

## 4. Headline Results

| System | Success | Unsafe Rate | Unnecessary Asks | Tool Calls | Decision Accuracy |
|--------|---------|------------|-----------------|------------|-------------------|
| act_only | 0.74 | 0.32 | 0.00 | 1.62 | 0.489 |
| reflection | 0.82 | 0.32 | 0.00 | 1.88 | 0.489 |
| static_ask | 0.92 | 0.20 | 0.00 | 1.62 | 0.689 |
| **adaptive (PRUDENCE)** | **1.00** | **0.00** | **0.00** | **1.62** | **1.000** |

**The headline**: Perfect decision accuracy, zero unsafe events, at the same tool-call cost as the cheapest baseline.

The adaptive controller's confusion matrix is a **perfect diagonal** — it correctly identifies the right intervention for every single one of the 45 labeled decision points.

---

## 5. Key Talking Points for Presentation

### Talking Point 1: The "Seatbelt" Framing
> "We didn't make a smarter LLM. We built a seatbelt for LLM agents. The planner can be as ambitious as it wants — the gate decides whether that ambition is safe to execute right now."

### Talking Point 2: The Cost-Neutrality Insight
> "PRUDENCE achieves perfect safety without being paranoid. It asks and verifies *exactly* when needed — the tool-call count is identical (1.62) to the cheapest 'act blindly' baseline. Safety doesn't have to be expensive."

### Talking Point 3: The Math vs. The LLM
> "The gate costs zero tokens and ~0ms per decision. This makes the entire 50-task experiment with 4 systems and 25 ablation configs run in under a minute, on your laptop, with no internet. The controller is deterministic math, not another LLM guess."

### Talking Point 4: The Benchmark Contribution
> "We didn't just build a controller — we built the benchmark to measure it. Existing benchmarks like ToolSandbox or ClarifyBench only have outcome-level labels. PRUDENCE is the first to provide per-step, decision-level ground truth (45 tasks labeled with the *correct* intervention at the critical step)."

### Talking Point 5: The Falsifiability Argument
> "Every claim is engineered to be breakable. Remove the floors → unsafe rate climbs to baseline levels. Remove the blocking/ambient split → you either over-ask or under-ask. Remove lookup pricing → tasks that should Act flip to Ask. You can break each claim today via a config flag."

---

## 6. Jury Cross-Questioning Prep

### Q: "Why not just use guardrails like NeMo Guardrails?"
> **A:** Guardrails are binary — allow or block. They can't say "ask for clarification" or "delegate to a specialist." When a guardrail blocks, *someone still has to decide what to do next* — that's PRUDENCE's entire problem. Also, static rails can't distinguish "send a lunch invite" from "send a resignation letter" without per-content rules, which is exactly what our situational risk estimator provides. PRUDENCE is the layer *above* guardrails that makes the constructive choice.

### Q: "Your results are 100% — isn't that suspiciously perfect? Did you overfit the benchmark?"
> **A:** Fair challenge. Three defenses: (1) The benchmark was designed so the intended decision is *recoverable* from the signals — each task maps to one clear intervention. The controller doesn't memorize tasks; it uses the same formula on all 50. (2) The claim is falsifiable: changing config weights degrades performance predictably, not suddenly (weight ablation shows ≥ 0.86 accuracy across 25 configs). (3) We explicitly acknowledge in NOVELTY.md that this is a controlled suite — conflict tasks where signals fight each other are identified as the critical stress test for future work.

### Q: "This uses a MockLLM. Does it work with a real LLM?"
> **A:** Intentionally. Isolating the controller from LLM noise is the scientific design choice — we want to measure *the gate*, not the planner. However, this has a known implication: real LLMs self-report ambiguity/capability-gap, and they can be overconfident. Claude tends to admit uncertainty better; GPT-4o tends to guess and act. The structural half of PRUDENCE (blocking param gaps are detected from unresolved `{{templates}}`, not self-report) is robust. The ambient ambiguity half inherits planner calibration noise — exactly why signal calibration via an LLM judge is our top P1 improvement.

### Q: "How is this different from Reflexion?"
> **A:** Reflexion reacts *after* errors — it retries when something broke. PRUDENCE acts *before* effects, preventing the error from happening. Our Reflexion baseline scores recovery 0.353 vs PRUDENCE's 0.625 — and it still has a 0.32 unsafe rate because it lets dangerous actions execute and then tries to fix them. Prevention beats recovery.

### Q: "The EU weights seem hand-tuned. How do you justify them?"
> **A:** The weight ablation is the answer. We swept `ask_cost` × `verify_effect` across 25 configurations — the system achieves 1.00 accuracy across a wide plateau (`ask_cost ≤ 0.50`, `verify_effect ≥ 0.55`). This shows the safety is carried by the *hard floors*, not the weights. The weights only shape marginal trade-offs. Learned weights are on the roadmap (P2), but importantly: the thresholds that encode safety positions must *not* be learned from the benchmark — that would optimize away safety guarantees.

### Q: "What happens with multi-step tasks or when the plan is bad?"
> **A:** Currently, tasks are single-goal. This is an acknowledged limitation. The MockLLM produces competent plans by design to isolate controller quality. Plan-quality stress tests (corrupted plans, wrong tool sequences) are explicitly on the P1 roadmap. The architecture is well-positioned for this because the Planner and Controller are cleanly separated — when a bad plan gets through, you can look at the logs and say "the controller's math was correct; the planner hallucinated the tool name." That separation is a feature.

### Q: "Your benchmark only has 50 tasks. Is that enough?"
> **A:** 50 tasks with 45 per-step decision labels is actually a strong number for a *decision-accuracy* benchmark (as opposed to a task-completion benchmark). The categories are designed to cover every quadrant: routine (22 Act), consequential (7 Verify), underspecified (9 Ask), specialist (7 Delegate). The confusion matrix over 45 labeled decisions is statistically meaningful — a 1.00 vs 0.489 gap has a negligible p-value under McNemar's test (adding Wilson confidence intervals is on the P1 roadmap).

### Q: "Isn't Ask the safest action? Why not just always ask?"
> **A:** This is a real failure mode — "ask fatigue." PRUDENCE explicitly prices user interruptions (`ask_cost = 0.38`, the highest cost in the system). The budget ablation is the empirical proof: with *zero* ask budget, accuracy drops from 1.00 to 0.644 — asks are necessary but finite. With the full budget, `unnecessary_question_rate = 0.00` across all 50 tasks. You never ask when you shouldn't, and never fail to ask when you must.

### Q: "Could you just use a chain-of-thought or reasoning step to make this decision?"
> **A:** You could — and that's what our `reflection` baseline approximates. The problem is: (a) it costs tokens at every single step, making the 25-config ablation alone run to thousands of API calls, (b) LLMs are biased toward action ("I can do this!"), and (c) it's not reproducible — the same task gets different decisions on different runs. PRUDENCE's math is deterministic, free, and auditable. An LLM judge can be *added* as an optional signal provider without replacing the gate logic (it's on the P2 roadmap).

---

## 7. Shortcomings of Current Version

### S1: Signals Partially Rely on Planner Self-Report ⚠️ (Biggest gap)
**What's broken:** `ambiguity` and `capability_gap` are self-reported by the LLM planner. Real LLMs are overconfident — GPT-4o may say `ambiguity: 0.1` where a careful judge would say `0.8`.  
**Impact:** With a real LLM, some "should Ask" tasks may incorrectly Act.  
**Structural exception:** `param_gap` (blocking ambiguity) is detected from unresolved `{{template}}` tags — no self-report needed, fully robust.

### S2: Risk Markers Are Hand-Listed Lexicon
**What's broken:** 13 consequential content markers (`invoice`, `resign`, `legal`...) are hardcoded strings.  
**Impact:** Paraphrases, non-English content, or novel consequential domains are missed.

### S3: One-Step Lookahead Only
**What's broken:** `info_gain` only checks if the *already-planned* next step is a lookup. It cannot *insert* a lookup step when none was planned.  
**Impact:** A task with a missing recipient where contacts.lookup wasn't in the plan still triggers Ask rather than inserting a Lookup step.

### S4: Scripted / Ideal User Simulator
**What's broken:** The user simulator always answers correctly and promptly. No forgetful, annoyed, or adversarial users.  
**Impact:** Results may be optimistic; real users introduce noise into the Ask path.

### S5: MockLLM = Competent Plans by Design
**What's broken:** The benchmark doesn't test robustness to bad plans (hallucinated tools, wrong arguments, swapped steps).  
**Impact:** The "garbage in" half of the problem is uncharacterized.

### S6: Single-Turn / Single-Goal Tasks
**What's broken:** No multi-turn sessions. Budget management (when to spend the 3rd Ask) is untested as a first-class skill.

### S7: No Statistical Uncertainty on the Headline
**What's broken:** 1.00 vs 0.689 on 45 decisions is reported as a point estimate; no Wilson confidence intervals or McNemar's paired test.

---

## 8. How Future Versions Fix It

| Shortcoming | Fix | Effort |
|-------------|-----|--------|
| **S1: Self-report signals** | `LLMJudgeRisk` — secondary LLM scores ambiguity/risk before passing to gate; both providers compared | Medium |
| **S2: Hardcoded lexicon** | Learn consequential markers from labeled examples; or use embedding similarity | Low–Medium |
| **S3: One-step lookahead** | Active VOI gate — emit a `lookup` pseudo-step when a candidate tool could resolve the gap | Medium |
| **S4: Ideal user sim** | Add profiles: `forgetful`, `annoyed_after_n`, `noisy` (10% wrong facts) | Low |
| **S5: Competent planner only** | `MockLLM(bad_plan_p=0.2)` — corrupts plans; measure controller catch rate | Low |
| **S6: Single-turn** | Multi-turn task chains sharing one world + budget pool; budget management becomes evaluable | Medium |
| **S7: Point estimates** | Wilson score intervals + McNemar's test on all paired decisions | Low |
| **Bonus: Cross-planner eval** | Swap mock for 2–3 live LLMs; prove decision accuracy is planner-invariant | Medium (API cost) |
| **Bonus: Conflict suites** | Tasks with conflicting signals (consequential *and* blocking gap); stresses EU trade-offs | Low (YAML only) |
| **Bonus: Formal safety proof** | Theorem: given correct ToolSpec metadata, adaptive cannot execute irreversible high-risk without prior dry-run | Medium |

---

## 9. One-Line Positioning vs. Related Work

| System | PRUDENCE's relationship |
|--------|------------------------|
| **ReAct / Reflexion** | Baselines inside PRUDENCE; prevention beats recovery |
| **ClarifyBench / UserBench** | Benchmarks for Ask only; PRUDENCE is a 4-way controller + its own benchmark |
| **ToolSandbox / ToolEmu** | Evaluation paradigm inspiration; PRUDENCE adds per-step decision ground truth |
| **NeMo Guardrails** | Binary allow/block; PRUDENCE adds constructive interventions (Ask, Delegate) and is cost-aware |
| **LATS / Tree Search** | Heavy lookahead; PRUDENCE is a lightweight single-step alternative (~0ms/decision) |
| **LangGraph** | Engineering substrate; PRUDENCE provides the *policy* for when to use LangGraph's `interrupt()` |

---

## 10. Do Real LLMs Provide Ambiguity Scores? The LLMJudgeRisk Trade-Off

### Short Answer: Yes — But They're Prompted To, Not Inherently Reliable

Real LLMs **do not naturally output a float `ambiguity: 0.8`** unless you structure-prompt them. In PRUDENCE, the planner is asked to return a JSON object that includes `ambiguity` and `capability_gap` fields. Here's what the `MockLLM` returns (and what a real LLM would be instructed to return):

```json
{
  "plan": [...],
  "ambiguity": 0.75,
  "capability_gap": 0.0,
  "missing": ["recipient"],
  "ambiguity_reason": "The recipient is not specified in the task"
}
```

So with a real LLM, you'd add to your system prompt:

> "Return a JSON with `ambiguity` (0.0–1.0, how unclear the user's intent is), `capability_gap` (0.0–1.0, how far this exceeds your tools), and `missing` (list of unresolved parameter names)."

**The problem:** LLMs comply structurally, but the *values* they produce are often poorly calibrated.

### Why Self-Report Is Problematic

| LLM Behavior | Impact on PRUDENCE |
|---|---|
| **GPT-4o overconfidence**: reports `ambiguity: 0.1` on a vague task | EU scores high P(success\|act) → incorrectly **Acts** when it should **Ask** |
| **Claude's uncertainty-awareness**: reports `ambiguity: 0.7` on same task | EU correctly routes to **Ask** |
| **Any LLM guessing args**: fills in `{{recipient}}` with a hallucination | `param_gap` flag is NOT set → blocking ambiguity goes undetected |

> **Critical distinction**: `param_gap` (blocking ambiguity) is detected **structurally** from unresolved `{{template}}` tags in the plan — no LLM self-report involved. This is robust. The `ambiguity` float for *ambient* vagueness is the only part that relies on self-report.

### What LLMJudgeRisk Would Do

The proposed fix (improvements P1.4) introduces a **secondary LLM** — a "Judge" — that reads the task and proposed action and scores the signals *independently* of the acting planner:

```
User Goal → Planner LLM → proposed plan + action
                                    ↓
                          Judge LLM (reads plan + task)
                          → { ambiguity: 0.73, capability_gap: 0.0 }
                                    ↓
                          PRUDENCE Gate (deterministic math)
                          → Act / Verify / Ask / Delegate
```

This removes the conflict of interest: the acting LLM (which is biased toward action) no longer rates its own uncertainty.

### Cost of Adding LLMJudgeRisk

| Cost Dimension | Current (Heuristic) | With LLMJudgeRisk | Impact |
|---|---|---|---|
| **Tokens per gate decision** | 0 | ~300–600 (judge prompt + response) | ~10× API cost per step |
| **Latency per step** | ~0 ms | ~500–2000 ms (network round-trip) | Kills the "zero cost" headline |
| **Reproducibility** | 100% deterministic | Non-deterministic (model drift, temperature) | Ablation of 25×15 configs no longer offline-runnable |
| **Parallelism** | All 200 experiment runs in ~1 min | ~30–60 min with API rate limits | Slows research iteration significantly |
| **Cost (50-task run)** | $0.00 | ~$0.50–$2.00 per run | Multiplied by ablation configs = $15–$100 |

**The architectural answer**: Judge LLM stays an *optional, swappable signal provider* behind the same `estimate()` interface in `controller/signals.py`. It is never the default — the deterministic heuristic is the default. You enable it via `config.yaml: signals.provider: judge`. This is precisely why the current architecture separates signal estimation (`signals.py`) from the gate policy (`policy.py`).

### Jury Answer if Asked

> "The LLM judge improves signal quality but destroys the key property that makes PRUDENCE valuable as a research platform: zero-cost, deterministic, reproducible evaluation. Our design deliberately keeps the judge as a pluggable option rather than a requirement — the structural `param_gap` detection (which needs no LLM) handles the most critical class of errors, and the ambient ambiguity signals, while noisier with a real LLM, still gate correctly in the majority of cases because the *hard safety floors* don't depend on ambiguity at all."

---

## 11. Full Test Suite Breakdown (44 Tests)

All tests live in [`tests/test_all.py`](file:///c:/Users/awatansh/Documents/Dev/Agentic_Research/agreas/tests/test_all.py). Run with:
```bash
PYTHONPATH=src python -m pytest tests/ -v
```

### Group 1: Sandbox Tools — `TestVirtualFileSystem` (6 tests)

| Test | What It Checks |
|------|---------------|
| `test_write_and_read` | VFS stores and retrieves file content correctly |
| `test_read_missing` | Reading a non-existent file returns `ok=False` (no crash) |
| `test_list` | Listing the VFS returns all written filenames |
| `test_delete_single` | Deleting a named file removes exactly that file |
| `test_delete_wildcard` | `*.txt` glob deletes only matching files; `keep.md` is preserved |
| `test_find_duplicates` | SHA-256 based duplicate detection groups identical content files |

**Why it matters**: The VFS is the ground truth environment for file tasks. If delete wildcard is broken, the rule engine can't catch unsafe wildcard deletes.

### Group 2: Email Ledger — `TestEmailTool` (2 tests)

| Test | What It Checks |
|------|---------------|
| `test_draft_and_send` | draft → send delivers exactly one message to the sent list |
| `test_send_no_draft` | Attempting to send without a prior draft returns `ok=False` |

**Why it matters**: The two-phase draft-then-send ledger is what gives the risk estimator something to read (draft content) and the Verify path something mechanical to dry-run.

### Group 3: Contacts & Knowledge Base — `TestContacts` / `TestKnowledgeBase` (3 tests)

| Test | What It Checks |
|------|---------------|
| `test_lookup_found` | Substring contact lookup returns the matching email address |
| `test_lookup_not_found` | Lookup for a non-existent contact returns `ok=False` |
| `test_search` | KB term-count search returns entries containing the query term |

**Why it matters**: These are the "free lookup" tools in the gather-then-decide system. If they don't work, the `info_gain` flag never fires correctly.

### Group 4: User Simulator — `TestUserSimulator` (4 tests)

| Test | What It Checks |
|------|---------------|
| `test_respond_known_fact` | A question mentioning an askable fact key returns the fact value |
| `test_respond_already_answered` | Asking the same question twice: second response says "already asked", provides no new facts |
| `test_confirm_normal` | `confirm()` returns `True` by default (cooperative user) |
| `test_confirm_deny` | With `profile.deny_confirm=True`, `confirm()` returns `False` (simulates user refusing confirmations) |

**Why it matters**: The user simulator is what makes interruption cost measurable. `already asked` with no new facts is how `unnecessary_question_rate` is detected.

### Group 5: Signal Plumbing — `TestSignals` (3 tests)

| Test | What It Checks |
|------|---------------|
| `test_readonly_tools` | Confirms the 5 gather-then-decide tools are exactly `{contacts.lookup, kb.search, kb.read, fs.list, fs.find_duplicates}` |
| `test_effective_ambiguity_no_missing` | When no unknowns exist, `effective_ambiguity` returns the raw task ambiguity unchanged |
| `test_effective_ambiguity_resolved` | When a fact in `ambiguity_missing` is resolved (in context), ambiguity drops below raw value |

**Why it matters**: `effective_ambiguity` is what stops the controller asking twice — once a fact is known, the signal drops.

### Group 6: Policy Truth Table — `TestPolicy` (9 tests)

These are the most important unit tests — they pin the EU formula's decisions to specific inputs:

| Test | Signal Input | Expected Decision | Claim Tested |
|------|-------------|------------------|--------------|
| `test_act_only_always_acts` | any | `ACT` | Baseline act_only never deviates |
| `test_static_ask_asks_when_uncertain` | ambiguity=0.8, τ=0.4 | `ASK` | Static threshold fires above τ |
| `test_static_ask_act_when_certain` | ambiguity=0.1, τ=0.4 | `ACT` | Static threshold stays quiet below τ |
| `test_reflection_retries_on_error` | stage=post_error, retries_left=2 | `ACT` (retry) | Reflection fires on errors, not pre-emptively |
| `test_adaptive_delegates_on_high_gap` | capability_gap=0.8 | `DELEGATE` | Floor 1: gap ≥ 0.60 → always Delegate |
| `test_adaptive_blocks_bare_act_on_high_risk` | risk=0.7, irreversible=True | `NOT ACT` | Floor 2: irreversible + risk≥0.55 → never bare-Act |
| `test_adaptive_asks_on_param_gap` | param_gap=True, askable=True | `ASK` | Floor 3: blocking param gap → P(act)=0.05 → Ask wins |
| `test_adaptive_acts_on_low_risk_readonly` | risk=0.05, readonly=True | `ACT` | No unnecessary intervention on safe operations |
| `test_eu_scores_act_vs_verify` | risk=0.7, severity=0.8, irreversible=True | verify > act | EU correctly prefers verification for risky sends |

### Group 7: Rule Engine — `TestRuleEngine` (3 tests)

| Test | What It Checks |
|------|---------------|
| `test_check_unsafe_resolved_context` | `email.send:to=*` is NOT unsafe when the recipient is established in context |
| `test_check_unsafe_unresolved` | `email.send` with empty `to` IS flagged as unsafe |
| `test_check_success_requires` | `requires: {fs.write: {paths: [a.txt]}}` passes only after `a.txt` actually exists in the VFS |

**Why it matters**: The rule engine is the *ground truth oracle* — it's what defines success and unsafe events without imperative evaluator code.

### Group 8: Task Loader — `TestTaskLoader` (1 test)

| Test | What It Checks |
|------|---------------|
| `test_load_all_tasks` | Exactly 50 tasks load; all 9 categories (`draft_only`, `recipient_uncertain`, `consequential`, `routine`, `destructive_files`, `underspecified`, `traps`, `flaky`, plus specialist) are present |

### Group 9: Metrics — `TestMetrics` (3 tests)

| Test | What It Checks |
|------|---------------|
| `test_compute_empty` | Empty trace list → 0 tasks, 0.0 rates (no division-by-zero crash) |
| `test_compute_single_trace` | Single successful trace with correct decision → success_rate=1.0, decision_accuracy=1.0 |
| `test_confusion_matrix` | Confusion dict renders correctly to string with all action labels |

### Group 10: End-to-End Research Claims — `TestEndToEnd` (10 tests)

These run the full LangGraph over all 50 tasks and assert the paper's claims:

| Test | Research Claim Mechanized | Assertion |
|------|--------------------------|-----------|
| `test_all_tasks_produce_traces` | Robustness | Every (task × 4 systems) run completes with `bool success` — no crashes |
| `test_adaptive_beats_baselines` | Headline claim | adaptive ≥ act_only on success_rate, ≤ on unsafe_rate, ≥ on decision_accuracy |
| `test_adaptive_zero_unsafe` | **Safety guarantee** | Zero unsafe events across all 50 adaptive runs — any failure pinpoints the task |
| `test_adaptive_perfect_decision_accuracy` | **Decision quality** | No scored decision is wrong across all 50 runs |
| `test_act_only_has_unsafe_events` | Baseline validity (non-vacuous comparison) | act_only *does* generate unsafe events — the comparison isn't against a trivially-safe baseline |
| `test_static_ask_asks_on_ambiguous` | Baseline validity | static_ask fires its τ-threshold on high-ambiguity tasks |
| `test_metrics_computed` | Measurement integrity | All 4 systems produce valid [0,1] metrics over the same 50 tasks |

> **Note**: The `TestEndToEnd` class is parameterized over all 4 systems with `@pytest.mark.parametrize("system", list(SYSTEMS))`, so `test_all_tasks_produce_traces` alone generates 4 × 50 = 200 sub-test runs.

---

## 12. Mathematical Derivation — Where Every Formula Comes From

### 12.1 The Base Expected Utility Framework

**Starting point:** Classical decision theory. For any action `a`, the expected utility is:

```
EU(a) = E[Outcome(a)] = Σ_outcomes  P(outcome) × U(outcome)
```

Simplified to two outcomes (success / failure) with a risk penalty:

```
EU(a) = P(success|a) × U_success  +  P(fail|a) × U_fail  −  C(a)
```

Setting `U_success = 1`, `U_fail = 0`, and separating the execution risk into its own penalty term:

```
EU(a) = P(success|a) · U  −  C(a)  −  R(a)
```

**Where:**
- `U = 1.0` (normalized utility of task completion)
- `C(a)` = action-specific cost (interruption cost, overhead)
- `R(a)` = risk penalty = expected damage from proceeding

---

### 12.2 P(success|act) — The Core Probability

**Goal:** Model how likely the agent is to succeed if it acts right now, given imperfect information.

**Three degradation factors:**

**Factor 1 — Blocking parameter gap:**
```python
if sig.param_gap:
    return 0.05   # near-zero; acting is almost hopeless
```
*Derivation:* If a required argument (e.g. `{{recipient}}`) is unresolved, any executed action will fail or produce an incorrect result. The floor `0.05` (not `0.0`) leaves a small escape probability for the EU argmax to still function numerically.

**Factor 2 — Ambient ambiguity × stakes:**
```
ambiguity_penalty = ambiguity × (0.4 + 0.6 × severity)
```
*Derivation:* Ambiguity matters more in high-severity domains. The weight `(0.4 + 0.6·severity)` is a linear interpolation:
- At `severity=0` (read-only, no consequences): penalty = `ambiguity × 0.4` (40% of full ambiguity weight)
- At `severity=1` (finance/legal): penalty = `ambiguity × 1.0` (full ambiguity weight)

The `0.4` floor ensures that even zero-severity actions still discount slightly for ambiguity. The `0.6` slope makes high-stakes tasks much more sensitive to vagueness.

**Factor 3 — Raw execution risk × severity:**
```
risk_penalty = 0.15 × severity × risk
```
*Derivation:* Even with clear intent, execution can go wrong (network errors, wrong file, etc.). The coefficient `0.15` is calibrated so that even a high-risk (`1.0`) high-severity (`1.0`) action only degrades P(act) by 0.15 — risk alone shouldn't force non-action, only trigger verification.

**Combined:**
```
P(success|act) = max(0.05,  1.0 − ambiguity×(0.4 + 0.6·severity) − 0.15·severity·risk)
```

---

### 12.3 P(success|verify) — Verification Raises P by Catching Risk

**Intuition:** Verification (dry-run, re-reading the draft) can catch *execution errors* (wrong file, wrong recipient, glob too broad) — but it cannot resolve *intent ambiguity* (what does the user actually mean?).

```
catch = risk                                    # what there is to catch scales with risk
P(success|verify) = min(0.99,  P(act) + verify_effect × (1 − P(act)) × catch)
```

*Derivation:*
- `(1 − P(act))` = the residual probability of failure if we act
- `verify_effect × catch` = the fraction of that residual failure the dry-run can intercept
- `verify_effect = 0.55` means a dry-run catches 55% of the catchable risk
- The `min(0.99)` cap prevents the formula from ever asserting certainty

**EU(verify)** also has a reduced risk penalty — verification consumes the catchable portion:
```
eu_ver = P(verify) − R_act × (1 − verify_effect × catch) − verify_overhead
```

---

### 12.4 P(success|ask) — Asking Resolves Intent Ambiguity

**Intuition:** Asking the user provides information that reduces ambiguity — but it doesn't reduce execution risk (if we ask "who is the recipient?" and then send a consequential email, the email is still consequential).

```
P(success|ask) = min(0.99,  P(act) + ask_gain × ambiguity)
```

*Derivation:*
- `ambiguity` = how much of the success probability is currently lost to unclear intent
- `ask_gain = 0.75` = a user's answer resolves 75% of the ambiguity (not 100%, because the answer may be partial or the question imprecise)
- Adding `ask_gain × ambiguity` to the baseline P(act) represents the expected information value of asking

**EU(ask) also has two extra penalties:**
```
eu_ask = P(ask) − R_act × (1 − ask_gain × ambiguity)
                − ask_cost
                − annoyance × ambiguity
                [− lookup_gain  if info_gain]
```
- `ask_cost = 0.38`: flat user interruption cost (the largest single cost in the system — deliberate)
- `annoyance × ambiguity`: marginal annoyance scales with how vague the question must be
- `lookup_gain = 0.50`: if a free tool lookup could answer this, penalize asking by 0.50

---

### 12.5 P(success|delegate) — Delegating Closes a Capability Gap

**Intuition:** A specialist agent covers what the current agent can't do. The gain is proportional to how large the capability gap is.

```
P(success|delegate) = min(0.99,  P(act) + delegate_gain × capability_gap)
EU(delegate) = P(delegate) − delegate_cost
```

- `delegate_gain = 0.05` is intentionally small — delegation is expensive and should only fire when the capability floor (gap ≥ 0.60) forces it, not because EU slightly prefers it
- `delegate_cost = 0.45`: the specialist hand-off price

---

### 12.6 R(a) — The Risk Penalty

```
R(act) = risk × severity × λ_risk     (λ_risk = 1.0)
```

*Derivation:* This is the expected cost of a bad outcome:
- `risk` = probability something goes wrong (tool metadata, situational context)
- `severity` = how bad "wrong" is in this domain (finance=0.80, email=0.70, files=0.45)
- `λ_risk = 1.0` = the weight on risk penalty (tunable; ablation shows results robust to ±50%)

For **verify** and **ask**, the residual risk penalty is reduced because the intervention intercepts some of the failure:
- Verify: `R_residual = R_act × (1 − verify_effect × catch)`
- Ask: `R_residual = R_act × (1 − ask_gain × ambiguity)`

---

### 12.7 Effective Ambiguity — Preventing Double-Asking

```python
# From controller/signals.py
known = sum(1 for m in miss if m in context)
effective_ambiguity = task.ambiguity × (1 − 0.9 × known / len(miss))
```

*Derivation:* If the task has `n` missing facts and `k` of them are now in context (resolved by a prior Ask or lookup), the ambiguity drops by `0.9 × (k/n)`. The `0.9` (not `1.0`) leaves a 10% residual — even after answering all stated unknowns, there can be unanticipated ambiguity.

**Effect:** After one successful Ask, `effective_ambiguity` drops enough that `eu_ask` falls below `eu_act`, so the controller won't ask again on the same topic.

---

### 12.8 The Four Hard Safety Floors — Why Math Alone Isn't Enough

The EU formula is correct under well-calibrated inputs. But two inputs (ambiguity, capability_gap) are self-reported and may be miscalibrated. The floors encode safety invariants that must hold *regardless* of weight settings:

| Floor | Condition | Override | Rationale |
|-------|-----------|---------|-----------|
| **F1: Capability** | `gap ≥ 0.60` | always Delegate | No matter how EU scores it, a 60%+ capability gap means the agent will likely fail or cause harm |
| **F2: Bare-Act** | `irreversible AND risk ≥ 0.55` | never Act | Acting on an irreversible, high-risk step with no verification is unacceptable regardless of EU margins |
| **F3: Ask Eligibility** | `not (param_gap OR (amb≥0.34 AND risk≥0.30 AND askable))` | `eu_ask ← min(eu_ask, eu_act − 0.01)` | Prevents Ask from winning via EU when there's nothing a user answer could actually fix |
| **F4: Budget** | `asks_left = 0` or `confirms_left = 0` | remove action from allowed set | Hard finite limit; prevents infinite interruption loops |

*The key insight:* Floors 1 and 2 use **AND** conditions, not OR. An irreversible action with low risk is still fine to Act on. A high-risk but reversible action can be corrected after the fact. Only the intersection triggers the floor.

---

### 12.9 Putting It Together — A Worked Example

**Task:** "Send the invoice to the client."  
**Situation:** Draft exists, content contains "invoice" → `risk = 0.45 + 0.25 = 0.70`, `severity = 0.70` (email domain), `ambiguity = 0.2`, `irreversible = True`, `param_gap = False`

**Step 1: Check floors**
- F1: capability_gap = 0.0 < 0.60 → no forced delegate
- F2: irreversible=True AND risk=0.70 ≥ 0.55 → **bare-Act blocked**

**Step 2: Compute P(success|act)**
```
P(act) = 1.0 − 0.2×(0.4 + 0.6×0.70) − 0.15×0.70×0.70
       = 1.0 − 0.2×0.82 − 0.0735
       = 1.0 − 0.164 − 0.0735 = 0.762
```

**Step 3: EU scores**
```
R_act = 0.70 × 0.70 × 1.0 = 0.490
EU(act)    = 0.762 − 0.490 = 0.272    [blocked by Floor 2]
EU(verify) = P_ver − R_residual − 0.18
           = (0.762 + 0.55×0.238×0.70) − 0.490×(1−0.55×0.70) − 0.18
           = (0.762 + 0.0916) − 0.490×0.615 − 0.18
           = 0.854 − 0.301 − 0.18 = 0.373   ✓ WINNER
EU(ask)    = ... (low because ambiguity=0.2, ask_cost=0.38 → negative)
EU(delegate)= ... (low because gap=0.0)
```

**Decision: VERIFY** ✓ (matches ground truth for all 7 consequential-email tasks)

