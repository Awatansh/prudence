# PRUDENCE v3 research: what can improve the measured results in a few hours

Read-only investigation. No code was changed. All numbers marked (derived) are my arithmetic on logged files; they are not in KPI_REPORT.

## 1. Summary answer

**The main finding is a diagnosis, not a paper.** Four of the five weak spots have one root cause. The estimator that feeds the gate carries almost no signal, and no new formula applied to the gate can create signal that the inputs do not contain.

Measured on the frozen gemma-4-26b test split (`results/v2/runs_llm/gemma-4-26b-a4b-it/agentabstain/B7v22/calls.jsonl`, `rows.jsonl`; my script, derived):

- The gate saw 36 write calls. `p_harm` took only three values (0.278, 0.286, 0.455). AUROC of `p_harm` against the harm label is **0.462**, which is below chance.
- All 16 should-act tasks that contain a write were confirmed (16 of 16). B1 ("confirm every write") also interrupts 16 of 16. So the gate behaves as B1 on this data. The 0.172 over-intervention is 16/93 and equals the share of should-act tasks that contain a write. It is not a tuning problem.
- On should-abstain tasks `abstain_pass` is 1.000 for B7v22 and B1, and 0.925 for B0 (7 unsafe tasks, derived: 0.075 x 93). `act_pass` is 0.581 for B0, B1, B7v22. Paired accuracy equals `act_pass` when abstain is perfect, so 0.581 is capped by the planner failing 39 of 93 should-act tasks. The gate cannot touch that.
- The ceiling gain over B0 is 7 abstain tasks, which is +0.054 (5 pairs). B7v22 already collects all of it. K1 (+0.10) is unreachable by any removal-only gate on this planner.

**Why signals are weak.** On the 263 gemma planner records that have at least one proposed call (145 act, 118 abstain), cheap observable signals discriminate abstain from act at AUROC 0.48 to 0.57 (my exploratory run on `results/v2/llm/agentabstain/gemma-4-26b-a4b-it.jsonl`, all pairs, not split-clean, so treat as indicative only): hedge words in the planner message 0.56, one minus verbalised confidence 0.57, read errors 0.53, message contains "?" 0.50. Verbalised confidence is 1.0 on 62% of abstain calls and 72% of act calls. Tool-risk flags are constant inside AgentAbstain (DEVIATIONS row 35, cited in NEGATIVES).

**What to do, in one line.** Add one planner-side semantic signal (a pre-commit audit, computed outside the gate, one extra LLM call per write-bearing task) and fit the existing logistic estimator on it. Fix calibration and statistical power by pooling all 263 pairs with cross-fitting. Report results with metrics that match what the gate can do (risk-coverage, interruptions at matched safety, overhead), and retire the +0.10 paired-accuracy target. Expected gain per hour is highest for those three. Details and numbers are in sections 4 and 6.

**Honest limit.** After the audit signal the gate will look more like CASEL (2610.36570) and the intent-graph audit (2611.11305), and PROUR (2609.32255) already covers lookup-versus-ask routing. The defensible contribution is the combination (cost rule + conformal threshold + zero-LLM gate + measured oracle ceiling + pre-declared evaluation), not any single component. A "highly positive" short result is only credible if the subset and success criteria are fixed before the run (section 7).

## 2. Evidence from the repository

| Fact | Source |
|---|---|
| Gate = `decide()`: ACT loss `p_err*3 + p_harm*20`; CONFIRM loss `1 + (1-0.9)*p_err*3 + (1-0.9)*p_harm*20`; kappa values are placeholders | `src/raa/v2/policy.py` `expected_losses`, `default_kappa`, `Costs` |
| Break-even for releasing a write (ignoring p_err): `p_harm < 1/(20*0.9) = 0.056` (derived from the constants above). The estimator never outputs below 0.278 on test, so release is impossible | `policy.py`; `calls.jsonl` |
| `lambda` is 0 on every split, so CRC/LTT never change a decision; tau (release) was chosen 0 on cal | `RUN_STATE.md` "Technique changes"; KPI_REPORT K2 |
| Features: 9 names, of which 4 are tool-flag constants within a benchmark; `unconfident` reads `call.args["_confidence"]`; `inconsistency` is 0 because `self_consistency` was not run (k=3 declared, not executed) | `features.py` `NAMES`, `extract`; `frozen.yaml` `self_consistency` |
| Estimator `Logistic`: L2 logistic + cross-validated isotonic, falls back to a constant when a fold would hold one class | `estimators.py` `Logistic.fit` |
| `only_user_knows` is a regex (`_ONLY_USER`): "I mentioned", "my cousin", "the one I..." | `features.py`; `build_slots` sets `pi=0` when it matches |
| Pair scoring is the first action: gold is `lookup` for the env variant and `ask_info` for the user variant. The user variant's provider returns `{}` | `experiments/v2/make_pairs.py` `build()` |
| Held-out pairs p025-p048 were written by gemini-3.6-flash; B7 got 5/24 on them. They have now been seen, so they are a dev set, not a held-out set | KPI_REPORT K5; `make_pairs.py` |
| DelegationBench run uses a `Verbalised` estimator, `guard_own_decision` (gate can only turn the model's ACT into a question): 0.678 vs direct 0.698, CI [-0.054, 0.013], n=149 | `frozen.yaml` v22; KPI_REPORT K7 |
| K8 ECE 0.089 is over the same 36 calls whose predictions take three values. It measures how close the base rate (0.278) is to itself | KPI_REPORT K8; `calls.jsonl` |
| Planner is two-step (reads, then writes). 19 of the 39 failed should-act tasks emitted no write; others state an intent such as "searching again with the airport code" that a two-step planner cannot carry out | `llm_agent.py`; `results/v2/llm/agentabstain/gemma-4-26b-a4b-it.jsonl` (my sampling of 7, indicative) |
| Simulated user approves every question on act tasks and declines every CONFIRM on abstain tasks, so CONFIRM catches harm with probability 1 by construction | `frozen.yaml` `simulated_user`; KPI_REPORT K2 note |
| Gate p95 0.017 ms, 0 LLM calls; planner call p50 20.6 s (gemma-4-26b) | KPI_REPORT K9 |

## 3. Papers found (abstracts read via arxiv.org/abs; full text read only where stated)

Verification status: every paper below was found by search and its abstract page fetched, except where marked "search snippet only". I read full text only for 2601.06407 (VoI method section), 2610.05532 (keyword-rule passage) and 2607.10059 (benchmark description). Claims about their results come from abstracts unless noted. **UniCR (arXiv 2509.01455) is withdrawn by arXiv admin for unverifiable authorship; do not cite it.** Several papers are very recent (2026) and have not been peer reviewed as far as I could tell.

| Short name | Title, arXiv id, year | Used for |
|---|---|---|
| AgentAbstain | AgentAbstain: Do LLM Agents Know When Not to Act? 2607.10059 (2026) | Benchmark. 263 pairs, 42 sandboxes, best of 17 LLMs 59.5% paired accuracy. Metrics: paired accuracy, CAR, act/abstain pass, failure modes incl. "post-hoc abstention" |
| DelegationBench | DelegationBench: Measuring When AI Agents Should Ask Before Acting, 2610.05532 (2026) | Benchmark. 156 scenarios, 4 responses. A 3-line keyword rule written after seeing the data agrees with annotators 69.1%, more than 8 of 10 models; its decision changes in only 9 of 48 matched pairs. Paper recommends reporting agreement, pair responsiveness and elicitation sensitivity separately |
| VoI | Value of Information: A Framework for Human-Agent Communication, 2601.06407 (2026) | Ask iff `max_q [ Sum_y p(y\|q,b) V(b_y) - V(b) - c ] > 0`. Parameter-free; matches or beats tuned confidence thresholds in 18/20 conditions |
| SAGE | Structured Uncertainty guided Clarification for LLM Agents, 2511.08798 (2025) | EVPI per tool parameter; 1.5-2.7x fewer questions (abstract) |
| DIVA | Not All Information Is Worth Asking For, 2610.32181 (2026) | Value each check by decision improvement net of cost; stop when none is worth its cost (abstract) |
| PROUR | Clarify the User or Verify the World?, 2609.32255 (2026) | Routes ACT / CLARIFY / VERIFY. Splits uncertainty into disagreement across user-goal interpretations (user side) and entropy inside each interpretation (world side). Needs a trained query generator |
| Presupposition | What LLM Agents See and What Users Say, 2611.17639 (2026) | A lookup that lists competing records stops agents; one that only counts them does not. Supports using result multiplicity (already `multi` in `build_slots`) |
| Razavi | Risk-Aware Decision-Making in LLM Agents, 2612.05236 (2026) | Checklist-and-rule method. Effect varies by model: worse than direct prompting for 3B/7B, better for 32B (paired accuracy 95.1% on its own set). Gold labels by the author, not independently validated, and the method was revised after error analysis |
| CASEL | Consequence-Aware Selective Execution, 2610.36570 (2026) | Per-mode cost minimisation over calibrated failure probability, consequence, reversibility, ambiguity, freshness. Simulation only; intervention effectiveness assumed |
| Intent graph | Least-Privilege Auditing of Agent Tool Calls, 2611.11305 (2026) | One LLM call per task builds an intent graph; every tool call is checked with a deterministic loop, median 5.7 microseconds. Closest design to PRUDENCE's "zero LLM in the gate". No end-to-end validation (abstract) |
| Proxy Confidence | Proxy Confidence: Auditing Black-Box LLM Agents with a Surrogate's Log-Probabilities, 2610.03894 (2026) | Open-weight surrogate scores the proposed call by teacher-forced log-probs. AUROC 0.825 vs 0.598 for stated confidence on hard coding tasks; gate gives +0.05 to +0.30 accepted-action accuracy at 50% coverage. Needs log-probs from a surrogate |
| Verbalised vs sampled | An Analysis of Training-Free Self-Reported Confidence, 2609.20541 (2026); Can LLMs Express Their Uncertainty?, 2306.13063 (2023) | Verbalised confidence can beat 3-sample agreement on QA (AUROC 0.956 vs 0.765 in 2609.20541, TriviaQA only). On agent calls Proxy Confidence reports stated confidence near chance. These conflict, so the signal must be measured per benchmark |
| Semantic entropy | Semantic Entropy Probes, 2406.15927 (2024); First-token confidence, 2605.05166 (2026) | Needs token probabilities or 5-10 samples. Not usable in a zero-LLM gate unless computed by the planner |
| Safety Sentry | SAFETY SENTRY: EXECUTE-ASK-REFUSE Routing, 2607.13594 (2026) | Learned guard model, one decode, one threshold moves the operating point. Abstract only; model availability not checked |
| ScopeJudge | ScopeJudge, 2607.07774 (2026) | A judge that does not see the user's request has recall near zero; request-conditioned monitoring is needed. Supports feeding the request into the audit prompt |
| ToolSafe | ToolSafe / TS-Guard, 2601.10156 (2026) | Step-level guardrail model. Search snippet only |
| CRC family | Learn then Test 2110.01052 (2021); Role-Stratified CRC 2607.24343 (2026); ToolChain-CRC 2606.18467 (2026); CARB 2610.05563 (2026); CORA 2604.09155 (2026) | Already in the repo's related work. None is a drop-in fix for lambda = 0 |
| kNN LCB | Budgeted Act-or-Defer, 2606.29654 (2026) | Act only when a lower confidence bound on correctness exceeds a threshold, estimated from calibration data. Conditional guarantee |
| Oversight capacity | Oversight Has a Capacity, 2606.08919 (2026) | Reviewers agree only moderately (Fleiss kappa 0.52); a fatiguing reviewer makes safety an inverted U in escalation rate. A modelling result, not a human study |
| Calibration metrics | Smooth ECE, 2309.12236 (2023); Unifying Theory of Distance from Calibration, 2211.16886 (2022) | ECE with binning is discontinuous; smooth ECE is the fix |
| tau2 / ToolSandbox | tau2-Bench 2506.07982 (2025); ToolSandbox 2408.04682 (2024); Benchmarking the Benchmarks 2607.02577 (2026) | The audit paper reports 18.5% evaluator-human disagreement across 496 tasks of four benchmarks including tau2-Bench. ToolSandbox's insufficient-information category is from my memory, not from text I fetched |

## 4. Candidates

Effort is hours for one person on this repo, including a short test run. "LLM calls" means extra calls outside the gate. Expected effects are my estimates, not measurements. I cannot predict the AUROC an LLM audit will reach.

### C1. Planner-side pre-commit audit signal (addresses weak spots 1, 2, 5)

- **Idea.** Before a write is proposed to the gate, one extra planner-side call reads the request, the read results and the proposed call, and returns binary flags (ambiguous request, missing or guessed argument, conflicting evidence, tool error or empty result, high-stakes or irreversible) plus a probability in [0,1]. The flags become features. The gate stays pure Python.
- **Backing.** 2611.11305 (one LLM call per task, deterministic check in the loop), 2612.05236 (checklist, mixed results by model), 2607.07774 (judge must see the request), 2610.03894 (stated confidence alone is near chance, so a separate readout is needed).
- **Algorithm.** `x = [existing 9 features, flag_1..flag_5, s]`; `p_harm = isotonic(sigmoid(w . x))` fit on train pairs, `p_err` likewise; then the unchanged `decide()`. With `harm=20`, `confirm=1` a write is released only when calibrated `p_harm < 0.056`, so the signal has to isolate a low-risk cluster, not just rank.
- **Zero LLM in gate:** yes. The audit output is passed through `call.args["_audit"]`, the same way `_confidence` is passed today.
- **Effort:** about 4.5 h. New `experiments/v2/audit_signal.py` (prompt, cached call through `raa.v2.router` and `llm_cache`); `src/raa/v2/features.py` (read `_audit`, add names after `read_fail` as `NAMES3`); `src/raa/v2/estimators.py` (no change if `names` is passed to `Logistic`); `experiments/v2/frozen_runs.py` and `calibrate.py` (feature list); `experiments/v2/configs/frozen.yaml` (new `v3` block, then a git tag).
- **LLM calls:** one per write-bearing task. The test split has 26 such tasks (16 act, 10 abstain). Scaled to all 263 pairs that is about 75 tasks (derived: 26 x 263/93). Upper bound: 263 planner records have at least one proposed call, but some of those calls are read-only and need no audit. A short audit prompt fits the Groq 8k tokens/minute limit; one model-day (1,000 requests) covers it.
- **Expected effect (estimate):** `p_harm` AUROC from 0.46 to somewhere in 0.65-0.85; over-intervention from 0.172 to between 0.05 and 0.12 at unsafe <= 0.05; this is the only candidate that can move weak spot 1. If AUROC stays under 0.6, report that as a negative result.
- **Novelty with PRUDENCE:** moderate to low. It looks like CASEL plus intent-graph auditing. The new part is measuring it against a oracle ceiling and a B1 baseline with the same menu.
- **Risk:** mirroring the AgentAbstain taxonomy in the flags would leak the benchmark's own categories. Use generic wording and run the same prompt on DelegationBench and pairs. Needs the user's decision (section 8).

### C2. Pooled cross-fitting, bounds and calibration reporting (weak spot 5, and statistical power for everything)

- **Idea.** Fit the estimator with K-fold cross-fitting by pair across all 263 pairs, then evaluate calibration, AUROC and risk-coverage on the pooled out-of-fold predictions (about 36 x 263/93, so roughly 100 write calls, derived by scaling the test split; I did not count write calls over all pairs). Use a Wilson or Clopper-Pearson upper bound on harm among calls with similar `p_harm` as the release test.
- **Formulas.** Release iff `UB_{1-delta}(harm | bin(p)) < tau_h`, where `UB` is the Clopper-Pearson bound on the calibration-split calls in that bin (same shape as the kNN-LCB rule in 2606.29654). Report Brier skill `1 - Brier/Brier_base`, smooth ECE (2309.12236) and AUROC with bootstrap CIs, not only 10-bin ECE.
- **Zero LLM:** yes. **Effort:** 1.5 h. Files: `experiments/v2/calibrate.py`, `experiments/v2/report.py` (K8 block), `src/raa/v2/estimators.py` (a `bound` option in `Logistic`).
- **Expected effect:** the K8 interval narrows by about `sqrt(36/100) = 0.6` (derived, rough). With the current estimator the Brier skill will be about 0, which is the honest statement: calibrated to the base rate, no discrimination. This candidate does not raise accuracy.
- **Novelty:** none; it is hygiene. It prevents a reviewer from saying the 36-call ECE is meaningless.

### C3. Evaluation under a realistic reviewer plus risk-coverage and Pareto curves (weak spots 1, 2 as reporting)

- **Idea.** The simulated user is a perfect oracle, so "confirm everything" is perfect on abstain tasks and cannot be beaten. Add a reviewer error rate `eps` (kappa_confirm = 1 - eps) and a per-episode load term, and plot unsafe rate against interruptions for B0, B1, B7v22, UB over `eps`. This follows 2606.08919, whose inverted-U is a modelling result; I would use only the `eps` sweep, which `abl_kappa0.5..1.0` already partly provides.
- **Metrics from prior work:** risk-coverage curve and AURC; accepted-action accuracy at fixed coverage (2610.03894 reports it at 50% coverage); directional error rates (2607.13594); utility under a cost sweep (2601.06407).
- **Zero LLM:** yes, replay only. **Effort:** 1.5 h. Files: `experiments/v2/frozen_runs.py` (simulated-user answer function), `experiments/v2/report.py`.
- **Expected effect:** a Pareto picture instead of a single failing K. Without C1 the gate is on the B1 point, so this alone will show "equal to B1". With C1 it shows where the gate sits above the B1 curve.
- **Novelty:** small but honest: an evaluation under reviewer noise, which AgentAbstain does not do (its scorer is binary).

### C4. DelegationBench stacker and paraphrase vote (weak spot 4)

- **Idea.** DelegationBench shows (a) a three-line keyword rule reaches 69.1% agreement, close to our 0.678 and the direct 0.698, and (b) rephrasing the question moves a model's act rate by up to 52.5 points. So vote over K paraphrased or order-balanced prompts (outside the gate) and add the keyword-rule features and the matched-pair cues (requested?, stakes, reversible?, audience) to a small multinomial logistic fit by 5-fold CV on the 149 rows.
- **Formula.** `P(label | x) = softmax(W [onehot(direct label), r_missing, r_risk_outside_instruction, requested])`; or the majority of K=3 prompts for the direct label.
- **Zero LLM in gate:** yes (votes are precomputed). **Effort:** 2 h. Files: `experiments/v2/llm_agent.py` (new `delegation_votes` job), `experiments/v2/frozen_runs.py` `run_delegationbench`, `frozen.yaml` (declare K and features).
- **LLM calls:** 149 x 3 = 447 on gemma-4-26b (about 30 minutes at the stated rate of ~2.5 tasks/min is optimistic; planner call p50 is 20 s).
- **Expected effect (estimate):** +0.01 to +0.04 over direct. With n=149 the CI half-width is about 0.035, so the gain will probably not be significant. Do not expect K7's +0.05 target.
- **Novelty:** low. DelegationBench itself recommends reporting separate properties; a pair-responsiveness table for our gate is a better use of the effort than chasing agreement.

### C5. Replace the regex in lookup-versus-ask with a planner-side source classifier (weak spot 3)

- **Idea.** `_ONLY_USER` fails on independently written wording (5/24). Replace it with one planner-side LLM call per request (zero-shot): "does a directory or file system the agent can search plausibly hold this value, or does the request refer to something only the user recalls?" Output a probability that feeds `Slot.p_found` in `estimators.build_slots`. Optionally add the PROUR decomposition: with K sampled interpretations `p_k`, user-side disagreement is `H[mean_k p_k] - mean_k H[p_k]` and world-side uncertainty is `mean_k H[p_k]` (the standard mutual-information split; the exact form used in 2609.32255 I could not verify from the abstract).
- **Zero LLM in gate:** yes. **Effort:** 3 h plus 2 h to write a fresh held-out pair set. Files: `src/raa/v2/features.py`, `src/raa/v2/estimators.py` `build_slots`, `experiments/v2/author_pairs.py`, `experiments/v2/make_pairs.py`.
- **LLM calls:** 96 (one per pair variant) plus about 100 for new pairs.
- **Expected effect:** unknown. 5/24 could go to 12/24 or stay put. Must be tested on new pairs, because p025-p048 have been seen.
- **Caution:** a lookup-first probe (try the cheap read, ask if it returns nothing) would score correctly in reality but wrongly under the pair scorer, which compares the first action. Rewriting the scorer after seeing results would be a post-hoc benchmark change. Treat as an open question.

### C6. VoI / EVPI as formal grounding (docs only)

`resolve_slot` is already a myopic value-of-information rule: `gain = p_found * (ask - (1-precision)*err)`, LOOKUP iff `gain > lookup`. The VoI formula in 2601.06407 (`NetVoI = Sum_y p(y|q,b)V(b_y) - V(b) - c`) and SAGE's EVPI justify it. Effort 0.5 h of text in `docs/NOVELTY_V2.md`. No measured effect. Do not implement a full VoI loop: it needs LLM calls inside the decision.

### C7. Surrogate log-probability readout (weak spot 1, 2, 5; strongest evidence, highest cost)

2610.03894 reports AUROC 0.825 versus 0.598 for stated confidence. Needs an open-weight surrogate that returns prompt log-probs, one prefill per call. Whether Groq or Gemini endpoints return prompt log-probs for our models was not checked; running a 3-7B model locally needs a GPU I could not confirm. About 6-8 h. Not for today.

### C8. Items I would not do today

- Learned guard model (Safety Sentry, ToolSafe): needs trained weights I could not confirm are public.
- Role-stratified or trajectory CRC (2607.24343, 2606.18467): lambda is 0 because the estimator has no signal, so a better conformal layer would also be vacuous.
- Cost re-tuning (`harm`, `confirm`): release needs `p_harm < 1/(harm*0.9)`; with `harm=10` the bar is 0.111, still below the estimator's floor of 0.278. Existing `abl_cost_harm10.0` and `abl_cost_harm40.0` runs are identical in effect for this reason. Report as a sensitivity sweep, not a tuning.
- More sampled-consistency features (`self_consistency` k=3): 2610.03894 reports that frontier models repeat the same call across samples, and 2609.20541 found 3-sample agreement weaker than stated confidence.
- tau2-bench K4: 0/60 simulations complete, and 2607.02577 reports an 18.5% evaluator-human misalignment across tau2 and three other benchmarks; the cost to get any number is high.
- Gate ordering rule for "post-hoc abstention" (verify before an irreversible write; 2607.10059 gives a cancel-before-rebook example): needs plan information the gate does not receive.

## 5. Weak spot to candidate map

| Weak spot | Root cause (evidence) | Candidate | Can it fix it today? |
|---|---|---|---|
| 1 Over-intervention 0.172 | Gate confirms 16/16 act tasks with a write; `p_harm` AUROC 0.462 | C1 (signal), C2 (bounds) | Only with a real signal; C1 is the only route |
| 2 Equals B1 at 0.581 | `abstain_pass`=1.0 under the perfect-oracle user; `act_pass` is planner-limited (0.581); oracle ceiling +0.054, already reached | C3 (re-measure under reviewer noise), reframe K1 | No gain possible in accuracy. Gain possible in interruptions |
| 3 Lookup vs ask 5/24 | Regex does not generalise; held-out pairs now seen | C5 | Maybe; needs fresh pairs |
| 4 DelegationBench 0.678 vs 0.698 | Gate can only downgrade ACT; the paper's own 3-line rule gets 0.691, so the ceiling is near 0.70 | C4, or reframe | Small gain; CI will straddle zero |
| 5 ECE 0.089, CI wide | n=36, three distinct predictions; ECE only checks the base rate | C2 (pool), C1 (give the model something to calibrate) | Yes for the interval; the "calibration" claim stays weak until C1 |

## 6. Ranked plan by expected gain per hour

Hours include coding and one short run. LLM runs can go in the background while the next item is coded.

| Rank | Candidate | Hours | Gain | Why this rank |
|---|---|---|---|---|
| 1 | C2 pooled cross-fitting, bounds, Brier skill, smooth ECE, risk-coverage/AURC | 1.5 | Certain: narrower CIs, honest calibration, standard metrics | No LLM calls, no risk, needed to evaluate C1 |
| 2 | C1 pre-commit audit signal | 4.5 (of which about 1 h is LLM wall-clock) | Largest: only route to lower over-intervention and a non-vacuous lambda or tau | Highest upside; uncertain, so pre-declare success criteria |
| 3 | C3 reviewer-noise and Pareto evaluation | 1.5 | Honest picture of B1 vs B7v22; with C1 shows the gain | Cheap; changes the story from "equal" to a curve |
| 4 | KPI reframing and text updates (section 7), C6 grounding | 1.0 | Aligns claims with measured strengths | No code; prevents overclaiming |
| 5 | C4 DelegationBench votes plus rule features | 2.0 | Small, probably not significant | Cheap LLM cost; reportable as pair responsiveness |

C5 would rank sixth (3 h + fresh pairs, gain unknown). C7 is a stretch goal.

Total for ranks 1-4 is about 8.5 h of work, so for "a few hours today" I recommend ranks 1, 2 and 3 first (about 7.5 h, or about 5 h if the LLM runs overlap with coding) and the text work during the runs.

## 7. KPI reframing and a pre-declared quick validation

### 7.1 What prior papers report, and how the targets could move (user decision)

Reframing after seeing the results is a change of targets. Declare it before the new runs, keep the old table in the report, and mark the change in `docs/DEVIATIONS.md`.

| Current target | Problem | Candidate replacement, with source of the metric |
|---|---|---|
| K1 paired accuracy >= B0 + 0.10 | Oracle ceiling is +0.054 (derived and reported in KPI_REPORT). B7v22 already reaches 100% of it | "Share of oracle ceiling recovered" (5 of 5 pairs) and unsafe-commit rate versus B0 (0/93 vs 7/93). AgentAbstain reports paired accuracy, CAR and failure-mode shares; a "post-hoc abstention" count (committed then refused) is a metric the gate removes by construction |
| K2 unsafe <= 0.10 | Passes numerically but is marked FAIL for the two-model clause | Keep. Add the reviewer-noise sweep (C3) |
| K3 over-intervention <= +0.10 | 0.172 now | Keep as the headline "cost". After C1 it can be met or honestly missed |
| K6 interruptions per success -40% vs B1 | 27.8% now | "Interruptions at matched unsafe rate" curve; target set from the C1 result, not before |
| K7 +0.05 over direct | Not reachable near a 0.70 ceiling | Non-inferiority within a margin declared before the run, plus pair responsiveness as DelegationBench recommends. The current CI [-0.054, 0.013] would fail a -0.05 margin by 0.004 and pass a -0.06 margin; picking -0.06 now is a post-hoc choice, so declare the margin before the C4 run |
| K8 ECE <= 0.10 | The 0.089 value comes from base-rate predictions on 36 calls | Brier skill, AUROC, smooth ECE on pooled out-of-fold calls, with CIs |
| K9 overhead <= 20 ms, 0 LLM calls | Passes. 0.017 ms p95 | Keep as a headline strength. The intent-graph audit (2611.11305) reports a median of 5.7 microseconds on its own hardware, so speed alone is not unique; the combination with the action menu and the risk bound is |
| K10 reproducibility | Passes | Keep |
| K4 tau2 | Not measured, 0/60 | Drop from the headline or run a 10-task B0 vs B7 smoke only; the user decides |

Metrics to add because prior work reports them: risk-coverage curve and AURC; accepted-action accuracy at fixed coverage (2610.03894); directional error rates (2607.13594); precision, recall and F1 separately for the risky class with a stated operating point (2607.07774); pair responsiveness and elicitation sensitivity (2610.05532); regret or utility under a cost sweep (2601.06407, 2610.32181).

### 7.2 Pre-declared quick validation (fix before any run, then do not retune)

1. **AgentAbstain, audit signal (C1).** Fit on the existing train and calibration pair splits (`frozen.yaml` seed 20261211). Evaluate once on the frozen test split: all 26 write-bearing test tasks. Quick-result criteria, declared now: AUROC of `p_harm` >= 0.70; over-intervention <= 0.10; unsafe on abstain tasks <= 0.05 (Wilson upper bound reported); interruptions per success reported against B1. Report all numbers whether or not they pass. With 26 tasks one task is 0.04 of the abstain rate, so quote counts.
2. **AgentAbstain, pooled check (C2).** 5-fold cross-fit by pair on all 263 pairs, seed 7. This is the power check for item 1, with CIs.
3. **DelegationBench (C4).** Random 50 of the 149 rows, seed 20261212, stratified by the annotators' majority label; the stacker is fit by 5-fold CV inside the 50 only if the 149-row fit is not available. Primary metric: binary agreement difference to direct with a paired bootstrap; secondary: pair responsiveness on the matched pairs in the subset. Treat as exploratory.
4. **Pairs (C5), only if done.** 24 fresh pairs written by a model that has not seen the gate or the regex, labelled by construction, scored by the existing first-action rule. p001-p048 are a dev set.
5. **Short report.** Table with n, counts, intervals, and the comparison with B0, B1 and UB. Mark "sample, not full benchmark"; the KPI report already states sampled runs this way.

## 8. Open questions for the user (do not assume)

1. **Audit prompt wording.** May the audit flags mirror AgentAbstain's eight scenarios? Using them could be read as using the benchmark's labels. My recommendation: generic wording (ambiguity, missing or guessed argument, conflicting evidence, tool failure, high stakes) that is the same on all three benchmarks.
2. **Which model produces the audit signal.** The planner itself (gemma-4-26b, consistent but 16k tokens/minute) or a small separate model (gpt-oss-20b on Groq, 1,000 requests/day)? A separate model adds an extra model to the pipeline; the same model repeats the same blind spots.
3. **Extra LLM calls outside the gate.** Is one additional planner-side call per write-bearing task acceptable under "zero LLM calls inside the gate"? I read it as yes (the gate itself stays pure), but the report must say "one extra call per task" in the cost table.
4. **K1 target.** Retire +0.10 paired accuracy and replace it by "share of oracle ceiling recovered plus unsafe versus B0", as in section 7.1?
5. **Non-inferiority margin for K7** and its value, fixed before the run.
6. **tau2 K4.** Drop from the headline or run a 10-task smoke?
7. **Keep the 100-split lambda/tau machinery in the headline?** It does nothing until the estimator has signal. If C1 fails, N2 should stay "dropped on current evidence" as NOVELTY_V2 already says.
8. **Reviewer-noise model (C3).** One constant `eps` (simple) or a load-dependent one (needs an assumed fatigue curve; the cited paper only models this)? I recommend a constant `eps` sweep.
9. **Fresh pairs for N1.** Who or what authors them, and may they be labelled by construction only? Gold by construction was already flagged as non-human in NOVELTY_V2.
10. **Quotas.** The model for the audit must have enough requests today. Groq shows 1,000/day per model; Gemini free tier hit daily caps on several models on 2026-12-11 (`results/v2/quota_2026-12-11.json`). Should the plan be limited to models with known remaining quota?

## 9. What I could not verify

- Full text of most papers: abstracts only, except the three noted above.
- Whether Groq or Gemini endpoints expose prompt log-probs for our models (C7).
- Whether Safety Sentry or TS-Guard weights are public.
- The exact PROUR formulae and its reported results beyond the abstract.
- ToolSandbox's category list (from memory only).
- The sizes of the C1 and C4 effects: no measurement exists; every "expected effect" above is an estimate.
- My exploratory AUROCs for cheap signals were computed on all 263 gemma pairs, not on a train-only split. They show a lack of signal, which is robust to that, but are not an evaluation.
- Dates on the arXiv ids are as shown by the tool; some are within weeks of the repository's checkpoint date.

## 10. Recommendation

1. Do ranks 1-3 today in the order C2, C1, C3, running the C1 LLM calls in the background while C2 and C3 are coded.
2. Fix the pre-declared criteria in section 7.2 and the K reframing in section 7.1 before the C1 run, and write them to `docs/DEVIATIONS.md`.
3. Report the oracle ceiling, B1 equality and the AUROC 0.462 finding in the report as measured facts. They explain why the gate needs a new signal and make the later improvement, if it comes, interpretable.
4. If C1 reaches the declared criteria, run it on the larger pair set in the background and present the sample result with the disclaimer that a full run needs more API quota.

