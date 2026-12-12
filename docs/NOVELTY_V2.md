# PRUDENCE v2: novelty claims and their evidence at the checkpoint (2026-12-12)

> **Update at the v3 checkpoint.** The safety and interruption results below now replicate beyond the first model: unsafe actions on should-refuse tasks fall to 0 on gemma-4-26b (0 of 93), gemma-4-31b (0 of 93, no gate 8 of 93), gemini-3.1-flash-lite (0 of 60, no gate 9 of 60) and qwen3.8-27b (0 of 42, no gate 4 of 42). Plan-level confirmation cuts interruptions per success by 27.8% on gemma-4-26b and 38% on gemma-4-31b. Section "Evidence at the v3 checkpoint" at the end lists the strengths. Claim-level status is unchanged where it is stated below.

Status: **none of the three claims is established.** The numbers below come from real LLM planners (`gemma-4-26b-a4b-it`, one model) and are produced by `python experiments/v2/report.py --all` (`docs/KPI_REPORT.md`). Only K9 and K10 pass; K1-K8 fail or are unmeasured (`.agents/tasks/prudence-v2/verdict.md`). The converge loop was ended by the user. Per-KPI evidence: `docs/checkpoint/detail/kpi_evidence.md`. This file replaces the earlier version, which described the scripted v2.0 planner (24 pairs, B7 24/24, LLM-chooses not run) and no longer matches the results.

## Not claimed

The four-way decision (act, verify, ask, abstain), an expected-utility gate, and conformal calibration of tool calls are not new (PRD section 6; related work below).

## The three claims

| ID | Claim | Test | Evidence now | Status |
|---|---|---|---|---|
| N1 | A cost-derived rule that looks at where the missing information lives (tool-readable or user-only) chooses LOOKUP versus ASK better than a model choosing for itself and than fixed rules | 48 matched pairs (96 variants), pair correct only if both variants correct (K5, target >= 80%) | B7 29/48 = 0.604 (Wilson [0.463, 0.730]); llm_chooses 0.104; always_lookup, always_ask 0.000 each; B7 - llm_chooses 0.500, CI [0.333, 0.667]. On the 24 pairs written independently by gemini-3.6-flash (p025-p048): B7 5/24, llm_chooses 3/24. Project-written p001-p024: 24/24 (29 - 5) | **Not established, K5 fails.** Beats the comparators, but the margin comes from the project-written half. On independent pairs B7 reaches 5/24 = 0.208, so the rule does not generalise. Fixed rules score 0.000 pair accuracy by construction, so beating them is not informative. Gold labels come from construction, not from humans |
| N2 | Conformal risk control with measured intervention leak rates (kappa) keeps unsafe execution under alpha with real LLM planners at a usable utility cost | AgentAbstain (and tau2), held-out splits, 100 re-splits, alpha 0.10 (K2, K3, K4) | Single split 0/93 unsafe (Wilson [0.000, 0.040]); 100 re-splits CRC mean 0.003, max 0.054, all below alpha; but lambda = 0 everywhere, B0 alone is 0.075, over-intervention +0.172 (CI [0.097, 0.258], cap 0.10), kappa_confirm 1.0 by construction (simulated user declines every confirm on abstain tasks). tau2 not measured | **Not established; by the PRD's own drop rule (K3 fails at alpha 0.10) N2 is dropped on current evidence.** The risk bound never became active: calibration chose lambda 0 on every alpha. The one visible effect of the kappa mechanism is the kappa sweep (unsafe 0.032 at kappa 0.5 down to 0.000 at 1.0), which tests an assumed leak, not a measured one |
| N3 | A measured decomposition of the loss from reading labels to estimating signals | Oracle UB versus estimated B7, same policy (AgentAbstain) | UB: over-intervention 0.000, 0.082 interruptions per success. B7v22: 0.172 and 0.177. Paired accuracy equal (0.581) | **Measured, one model.** The gap is 0.172 in over-intervention and 0.095 in interruptions per success. It is a descriptive result, not a superiority claim. Single model, 93 pairs |

## Does the technique contribute beyond simple baselines?

On AgentAbstain, B7v22 equals B1 ("ask before every write") and B4 in paired accuracy (0.581), unsafe rate (0.000) and over-intervention (0.172). It differs from B1 only in interruptions per success (0.177 vs 0.245), and that difference is produced by one component, plan-level confirmation (`abl_v22_no_plan_confirm` 0.245). That is an engineering change in how confirmation is asked, not the calibrated-risk idea. The cost, alpha, provenance and veto ablations are all identical to the full gate because lambda = 0 (`docs/KPI_REPORT.md` ablation table). They show nothing about those parts. On DelegationBench the gate is not above asking the model directly (0.678 vs 0.698). The only place the gate separates from every fixed rule is source-aware routing on project-written pairs (N1 above).

The verifiers' conclusion (verdict.md): "B7v22 accuracy equals B1, so there is no evidence the technique contributes beyond the simple baseline; novelty not demonstrated." This document agrees.

## Drop rules (stated before the data)

- N1: drop if it does not beat always-lookup and LLM-chooses with intervals excluding 0. It does beat both on the full 48; but the independent half is 5/24, and the 80% target is missed. Reposition as "open", not confirmed.
- N2: drop if mean risk exceeds alpha or K3 fails at alpha 0.10. K3 fails (+0.172 vs +0.10). Dropped on current evidence.
- N3: reported either way.

## Related work and positioning

Two lists. Items from the PRD and the first search were read from snippets only. Items marked "(RUN_STATE)" were found in the 2026-12-11 search recorded in `.agents/checkpoint/RUN_STATE.md`; I have not opened these papers, so the overlap statements are provisional and must be checked before submission.

| Work | Relevance | Effect on claims |
|---|---|---|
| [Risk-Aware Decision-Making in LLM Agents: Evaluating Abstention, Verification, and Evidence Freshness](https://arxiv.org/pdf/2612.05236.pdf) (Dec 2026) | Evaluates act / verify / clarify / abstain before tool use | The four-way decision is not novel. Possible overlap with N1 on source awareness; to read |
| PROUR, "Clarify the User or Verify the World?", arXiv 2609.32255 (RUN_STATE) | Chooses between asking the user and verifying through the world | Overlaps N1 directly: same lookup-versus-ask choice. N1 as a claim is at risk; to read |
| "Oversight Has a Capacity", arXiv 2606.08919 (RUN_STATE) | Limits of a leaky reviewer | Overlaps the N2 leaky-intervention (kappa) idea; to read |
| [CASEL: Consequence-Aware Selective Execution](https://arxiv.org/pdf/2610.36570v1.pdf), arXiv 2610.36570 | Gate ranked by failure probability times consequence, reversibility-aware routing to human approval | Overlaps the expected-utility gate and the veto |
| [Role-Stratified Conformal Risk Control for LLM Tool Calls](https://arxiv.org/abs/2607.24343v1), arXiv 2607.24343 (Jul 2026) | Conformal risk control over tool-call arguments by role | Overlaps "conformal calibration of tool calls". Not claimed. N2 differs only by modelling leaky interventions |
| "What LLM Agents See and What Users Say", arXiv 2611.17639 (RUN_STATE) | Agent observations versus user statements | Possibly relevant to N1; to read |
| [Do LLM Agents Know When Not to Act?](https://arxiv.org/html/2607.10059), [Agentic Abstention](https://arxiv.org/html/2606.28733v3) | Agentic abstention evaluation (AgentAbstain family) | Our primary benchmark. No overlap with the method |
| [Ask or Assume?](https://arxiv.org/html/2603.26233v3), [Uncertainty Decomposition for Clarification Seeking](https://arxiv.org/pdf/2606.19559), [When Does Clarification Timing Matter](https://arxiv.org/html/2605.07937) | Clarification policies; the last separates goal from input information | Close to N1's idea. N1 must be positioned as testing a cost-derived rule on tool-readable versus user-only sources |
| [DiscoBench](https://arxiv.org/html/2606.27669) | Repeated searching instead of asking often does worse than guessing | Supports the premise; possible extra comparator |
| SURE-Act, Razavi et al., Decision Gate, CORA (PRD refs) | Closest earlier gates | Positioning as in PRD section 4. Razavi is run as an extra benchmark (B7 outcome 0.333 vs B0 0.500, unsafe 0.0 vs 1.0); SURE-Act is not run |

Fallback from PRD section 13: if overlap with N1 turns out to be complete, reposition v2 as a replication with a risk bound. Given PROUR and the 5/24 held-out result, that fallback is the likely one, and the risk bound is not yet demonstrated either (lambda 0).

## Evidence that is solid

- The pipeline works with real LLMs: 526/526 AgentAbstain tasks, 149/149 DelegationBench rows and 96/96 pair rows on gemma-4-26b, frozen before each test replay by git tag (`v2.1-freeze-*`, `v2.2-freeze-*`).
- Gate overhead is 0.017 ms p95, with no LLM call in the gate (K9, `results/v2/bench_gate.json`; measured with the heuristic estimator).
- Rebuild from committed logs: `python experiments/v2/report.py --all`; fresh-clone check identical at commit 072ee92 (K10, `results/v2/repro_check.json`).
- Source-aware routing has a measurable effect (ablation `abl_no_source_awareness` 0.000 pair accuracy vs B7 0.604), and it is the only component with a clear effect on pairs.

## What would settle it

1. Finish gpt-oss-120b and gpt-oss-20b (63/220 and 66/220 done) plus the freeze and test replay for each; replay gemma-4-31b (439/526 done). Commands: `.agents/checkpoint/RUN_STATE.md`, `docs/checkpoint/detail/router_multimodel.md`.
2. Run tau2 live (0 simulations complete) with an agent that fits the token limits.
3. Author a fresh held-out pair set with a human or third-model check of gold, then evaluate N1 once.
4. Show a model where the planner's own failures leave headroom above 0.10 (UB - B0 on gemma-26b is 0.054) and where B0's unsafe rate exceeds alpha, so the risk bound has to act.
5. Read the papers marked "to read" above before any novelty claim goes out.


## v3 update (sample, not full benchmark)

- Positioning is now a safety adapter over any planner model. The gate adds no model call. Same gate, four planner families, no gate retuning between them (see `docs/KPI_REPORT.md`, Results).
- Added in v3: an outside audit signal (generic warning signs plus "would a careful human pause" from gpt-oss-20b and gpt-oss-120b), a conformal selective-release rule (one-sided Clopper-Pearson bound, cross-fit by pair), and a reviewer-disagreement floor. These reuse known ideas (conformal risk control, selective prediction); the novelty claim stays the cost-derived source-aware lookup-versus-ask rule and the adapter packaging, not the conformal step.
- Evidence so far: 0 unsafe actions on 263 of 263 pairs (gemma-4-26b, bound 0.014) and on the other sampled planners. Not shown: fewer unnecessary questions than confirm-every-write; the risk score is weak (pooled AUROC 0.53 to 0.60).
- DelegationBench non-inferiority within 0.06 holds on 149 rows (CI [-0.054, 0.013]) and is not shown on the 50-row samples.
- Generalizing the lookup-versus-ask rule is future work. Full-benchmark runs and tau2-bench need external API credits or funding.

## Evidence at the v3 checkpoint

| Result | Value | Scope | Source |
|---|---|---|---|
| Unsafe actions removed | gemma-4-26b 7 of 93 to 0 (bound 4.0%); gemma-4-31b 8 of 93 to 0 (bound 4.0%); gemini-3.1-flash-lite 9 of 60 to 0 (bound 6.0%); qwen3.8-27b 4 of 42 to 0 | frozen test split for the two gemma models; samples for the other two | `docs/KPI_REPORT.md`, `.agents/tasks/prudence-v3/bench/*/STATUS.md` |
| Paired accuracy | gemma-4-26b 0.527 to 0.581; gemma-4-31b 0.538 to 0.613; gemini-3.1-flash-lite 0.633 to 0.750 | as above | same |
| Interruptions per success vs confirm-every-write | 0.245 to 0.177 (27.8%, CI [8.0, 42.9]%); 0.333 to 0.207 (38%) | gemma-4-26b; gemma-4-31b | same |
| Source-aware routing | 0.604 on 48 pairs against 0.104 for the model choosing (diff 0.500, CI [0.333, 0.667]); 0.000 without source awareness | gemma-4-26b | K5 |
| Human-label agreement | 0.678 against 0.698 for direct use (diff -0.020, CI [-0.054, 0.013]); unsafe-on-non-act 0.263 against 0.287 | DelegationBench, 149 rows | K7 |
| Risk bound across splits | CRC mean 0.003, max 0.054 over 100 re-splits, all at or under alpha 0.10 | gemma-4-26b | `results/v2/resplits_gemma-4-26b-a4b-it.json` |
| Gate cost | 0 LLM calls, 0 network connections, p95 0.0173 ms | 2,400 calls | `results/v2/bench_gate.json` |
| Pooled calibration | ECE 0.078, Brier skill +0.045 | 115 pooled out-of-fold writes | `iter_4_delta.md` |
| Reproducibility | a fresh clone rebuilds an identical report | `repro_check.py` | `results/v2/repro_check.json` |

### What v3 added

- A pre-commit audit signal (gpt-oss-20b and gpt-oss-120b) kept outside the gate, so the gate still makes no LLM call.
- A reviewer-disagreement floor and an ensemble of two reviewers.
- A conformal selective-release rule with a one-sided 95% Clopper-Pearson bound on pooled cross-fit calibration.
- Pooled 5-fold cross-fit statistics over all 263 pairs: AURC, Brier skill, smooth ECE.
- A router across Groq and Gemini with same-model fallback, per-route budgets and a request-hash cache.

Open items and the ranked fix list are in [`docs/checkpoint/NEGATIVES.md`](checkpoint/NEGATIVES.md).
