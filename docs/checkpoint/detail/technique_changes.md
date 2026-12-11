# Technique changes, v2.0 to v2.2, with measured effect

Sources: `.agents/checkpoint/RUN_STATE.md` ("Technique changes"), `docs/DEVIATIONS.md` rows 33, 38-41, `experiments/v2/configs/frozen.yaml` (`v22` block), `docs/KPI_REPORT.md`. All v2.2 design choices used the gemma-4-26b train and calibration splits only; the test split was replayed once after each freeze tag (`v2-freeze`, `v2.1-freeze-<model>`, `v2.2-freeze-<model>`).

| Version | Change | Measured effect on gemma-4-26b test | Outcome |
|---|---|---|---|
| v2.0 | Scripted planner, gate with heuristic estimator, CRC/LTT lambda | B7 = B1 on every metric; lambda 0 | Not evidence for any KPI (planner supplies the answer key) |
| v2.1 | Real LLM planner (two-step: read-only calls run in the benchmark env, then write proposals with verbalised confidence); logistic + isotonic estimator on train split; verbalised estimator for DelegationBench; 48 pairs with 24 independently authored; LLM-chooses comparator | AgentAbstain B7 0.581 (= B1); DelegationBench B7 0.584 vs direct 0.698; pairs B7 0.604 | Planner and benchmarks are real; gate gain is zero over B1 |
| v2.2 plan-level confirmation | One confirmation per episode covers the remaining writes; a declined plan stops the episode | Interruptions per success 0.245 to 0.177 (27.8% vs B1, CI [8.0, 42.9]%); target 40% | Helped, short of K6. The only v2.2 component with a measurable effect (`abl_v22_no_plan_confirm` 0.245) |
| v2.2 risk-budget release threshold tau | CRC bound on cal unsafe (alpha), then minimum declared cost (harm x unsafe + confirm x interruptions), grid 0 to 1 step 0.025 | Cal picked tau = 0 (`cal_unsafe_by_tau` stays at 0.0476 for every tau tried in the printed grid, config.json of B7v22) | No effect (`abl_v22_no_release` identical to B7v22) |
| v2.2 `read_fail` feature | Share of failed reads added to the logistic features | No effect on test (`abl_v22_no_read_fail` identical) | No effect |
| v2.2 DelegationBench guard | The gate can only turn the model's own ACT into a question | Agreement 0.678 vs direct 0.698 (diff -0.020, CI [-0.054, 0.013]); v2.1 B7 was 0.584 | Recovered 9.4 points of the 11.4-point v2.1 loss; still not above direct |
| Bug fix | `Logistic.fit` falls back to a constant when a class has fewer than 2 examples (re-splits crashed otherwise) | Main gemma-26b fit unchanged (identical p_harm on all 36 test calls) | Fixed (DEVIATIONS 40) |

Not changed on purpose: the pairs/N1 rule (held-out 5/24 shows the "only the user knows" regex does not generalise; changing it after seeing the test pairs would tune on test), the cost table (`costs` in frozen.yaml), alpha 0.10.

## Measured limits that bound further technique work

- K1 on gemma-26b cannot reach +0.10 with any gate: UB - B0 = 0.054 (RUN_STATE "Measured limits", `docs/KPI_REPORT.md` UB row).
- The calibration signal is thin: 12 train pairs with a critical call for gemma-26b, 7 for gemma-31b (calibration files; 31b is from the partial 439/526 log, exploratory). CRC and LTT select lambda 0 for both models. The "calibrated risk control" part of the technique never activated on real LLM output.
- Over-intervention (0.172) is the same for B1, B4, B7 and B7v22; no gate version has lowered it.

## Open technique questions (not worked, see NEGATIVES.md for status)

1. Whether to replace the regex source rule in N1 with a rule learnt or derived from tool metadata, and test it on a newly authored held-out set.
2. Whether a gate on a model with a higher act-pass rate (gpt-oss-120b) leaves headroom above 0.10; unknown, no replay exists.
3. A real-user (non-always-declining) simulation for the kappa values.
