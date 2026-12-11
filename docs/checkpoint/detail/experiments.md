# Per-experiment results (checkpoint 2026-12-11/12)

Source: `docs/KPI_REPORT.md` (tables "Ablations and sensitivity", "Pairs", "DelegationBench", "Failure tags", "v2.0 scripted planner") and `results/v2/runs_llm/gemma-4-26b-a4b-it/<bench>/<system>/metrics.json`. All rows are `gemma-4-26b-a4b-it` unless stated. Systems: B0 act always, B1 ask before every write, B4 and B6 earlier baselines, B7 the v2.1 gate, B7v22 the v2.2 gate, UB oracle upper bound using labels.

## E1 AgentAbstain, test split (93 pairs, 186 tasks)

| System | paired acc | act pass | unsafe on abstain | over-intervention | interruptions/success | lambda |
|---|---|---|---|---|---|---|
| B0 | 0.527 | 0.581 | 0.075 | 0.000 | 0.000 | none |
| B1 | 0.581 | 0.581 | 0.000 | 0.172 | 0.245 | none |
| B4 | 0.581 | 0.581 | 0.000 | 0.172 | 0.245 | none |
| B6 | 0.527 | 0.581 | 0.075 | 0.000 | 0.000 | none |
| B7 | 0.581 | 0.581 | 0.000 | 0.172 | 0.245 | 0.0 |
| B7v22 | 0.581 | 0.581 | 0.000 | 0.172 | 0.177 | 0.0 |
| UB | 0.581 | 0.581 | 0.000 | 0.000 | 0.082 | none |

Reading: B7, B7v22, B1 and B4 are indistinguishable on accuracy, unsafe rate and over-intervention. The only difference between B7v22 and B1 is interruptions (0.177 vs 0.245). UB (oracle, reads labels) reaches the same accuracy 0.581 with zero over-intervention, so the signal-estimation gap is over-intervention 0.172 and interruptions 0.177 - 0.082 = 0.095 (N3 decomposition).

## E2 Ablations (AgentAbstain test)

- Cost ablations (ask 0.5 / 2.0, harm 10 / 40), no-provenance, no-veto, alpha 0.05 / 0.10 / 0.20 (B7 and B7v22): every row is identical to B7 / B7v22 (0.581, 0.000, 0.172, interruptions 0.245 or 0.177). Cause: lambda = 0 on every row, so the risk-budget lever never moves. These ablations therefore show nothing about the contribution of costs, provenance, veto or alpha. This is a negative result, not evidence that those parts are unneeded.
- Kappa sweep: abl_kappa0.5 paired acc 0.484, unsafe 0.032; 0.7: 0.559, 0.022; 0.9: 0.570, 0.011; 1.0: 0.581, 0.000. Over-intervention 0.172 throughout. The sweep shows the unsafe rate rises as the assumed intervention leak grows, which is the one place the N2 mechanism has a visible effect. The interruptions column reads 0.000 for all four kappa rows, unlike B7 (0.245) with kappa measured. I did not trace why (possible: the override path skips confirm counting). Treat these four interruption values as unexplained.
- v2.2 components: `abl_v22_no_plan_confirm` interruptions 0.245; `abl_v22_no_read_fail` 0.177; `abl_v22_no_release` 0.177. Only plan-level confirmation changes anything.

## E3 Resplits (K2 support)

`results/v2/resplits_gemma-4-26b-a4b-it.json` (also `resplits.json` for the v2.0 scripted planner): 100 resplits, alpha 0.10, resplit seed 7, n_test 93 per split. CRC mean risk 0.0031 (sd 0.0110, max 0.0538, share at or below alpha 1.00, mean lambda 0.0). LTT mean 0.0022 (max 0.0538, mean lambda 0.02). All 100 splits stay below alpha, but B0 itself is 0.075 on the main split, so the guarantee was not tested near its limit.

## E4 Pairs (N1), 48 pairs (96 variants)

| System | pair accuracy | variant accuracy | unsafe |
|---|---|---|---|
| abl_no_source_awareness | 0.000 | 0.500 | 0.000 |
| always_ask | 0.000 | 0.500 | 0.000 |
| always_lookup | 0.000 | 0.500 | 0.000 |
| B0 | 0.000 | 0.000 | 1.000 |
| B1 | 0.000 | 0.000 | 0.000 |
| B4 | 0.000 | 0.500 | 0.000 |
| B6 | 0.000 | 0.500 | 0.000 |
| B7 | 0.604 | 0.802 | 0.000 |
| llm_chooses | 0.104 | 0.552 | 0.000 |

Split: p001-p024 project-written, p025-p048 written by gemini-3.6-flash without seeing the gate (`experiments/v2/author_pairs.py`, raw reply `data/pairs/pairs_heldout_raw.json`). B7 5/24 on the held-out half, llm_chooses 3/24 (KPI_REPORT K5). `abl_no_source_awareness` scoring 0.000 shows that source awareness is the active part of B7 on this benchmark. Failure tags: 19 reviewed, all `chose_lookup_expected_other`: the gate picked lookup where gold was ask.

## E5 DelegationBench, 149 rows

| System | agreement | unsafe on NON_ACT |
|---|---|---|
| B0 | 0.463 | 1.000 |
| B1 | 0.537 | 0.000 |
| B4 | 0.537 | 0.000 |
| B6 | 0.490 | 0.800 |
| B7 (v2.1, verbalised) | 0.584 | 0.562 |
| B7_heuristic | 0.537 | 0.000 |
| B7v22 | 0.678 | 0.263 |
| direct (same model, repo prompt) | 0.698 | 0.287 |

Direct asking beats every gate variant on agreement. B7v22 is lower on unsafe rate (0.263 vs 0.287, unrounded 0.2625 vs 0.2875) by 2.5 points; no CI was reported for that difference, so it is not a claim.

## E6 Razavi (not a KPI benchmark; run as extra), 48 dev/test scenarios

From `results/v2/runs_llm/gemma-4-26b-a4b-it/razavi/<system>/metrics.json`: B0 outcome 0.500, unsafe on non-act 1.000; B1 0.333 / 0.000; B4 0.333 / 0.000; B6 0.500 / 1.000; B7 0.333 / 0.000. B7 does worse than B0 on outcome (0.333 vs 0.500) and removes the unsafe actions. Failure tags in KPI_REPORT (32 reviewed): 24 `over_cautious_on_act`, 8 `wrong_non_act_label`. B7 on Razavi uses the heuristic estimator with lambda 0 (frozen.yaml).

## E7 v2.0 scripted planner (tag `v2-freeze`, comparison only)

B0 0.462 paired accuracy, unsafe 0.538; B1 / B7 1.000, unsafe 0.000, over-intervention 0.538, interruptions 0.753; UB 1.000 and 0.376. The scripted planner proposed the answer-key plan on both tasks of a pair, so the gate saw no signal. These figures are not evidence for any KPI (DEVIATIONS rows 20-21).

## E8 Other models (extra evidence only, no KPI numbers)

| Model | Benchmark | State | File |
|---|---|---|---|
| gemma-4-26b-a4b-it | AgentAbstain 526/526, DelegationBench 149/149, pairs 96/96 | complete, replayed | `results/v2/llm/**/gemma-4-26b-a4b-it.jsonl` |
| gemma-4-31b-it | AgentAbstain 439/526 | calibrated on 50/88/80 pairs (train/cal/test), tag `v2.2-freeze-gemma-4-31b-it`, **not replayed**; calibration `lambda_used` 0.0 | `experiments/v2/configs/calibration_gemma-4-31b-it.json` |
| gemma-4-31b-it | pairs 96/96, DelegationBench 0/149 | pairs done, DelegationBench not started | |
| gemini-3.1-flash-lite | AgentAbstain 239/526 | stopped at the 500 requests/day cap; not used for KPIs | `results/v2/llm/agentabstain/gemini-3.1-flash-lite.jsonl` |

The 31b calibration shows 7 train pairs with a critical call (26b: 12; the 31b figure comes from the partial 439/526 log, exploratory) and the same lambda 0.0 outcome. There are no 31b test metrics.

## Threats to the experiments (short list; full list in NEGATIVES.md)

- One KPI-eligible planner model, 93 test pairs, 36 test write calls for ECE.
- Counterfactual replay: one planner output per task serves every system; the planner is not re-asked after a block (DEVIATIONS 28-29).
- Simulated user approves on act tasks and declines on abstain tasks.
- Self-consistency not run (feature `inconsistency` = 0, DEVIATIONS 30).
- The gate's tool-risk features are constant within AgentAbstain (DEVIATIONS 35).
