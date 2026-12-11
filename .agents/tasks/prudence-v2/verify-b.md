# Verify group B (K5-K7), independent re-run

I re-ran `python experiments/v2/report.py --kpi K5`, `K6` and `K7` and recorded the printed values. They replace the values in the earlier verify-b.md, which no longer match current output.

| KPI | Measured (gemma-4-26b-a4b-it) | Target | Result |
|---|---|---|---|
| K5 | B7 29/48 = 0.604, Wilson [0.463, 0.730]. On the 24 held-out LLM-authored pairs (p025-p048) B7 gets 5/24 and llm_chooses gets 3/24. Always-lookup and always-ask score 0.000. | >=80% of >=48 pairs both correct | FAIL (0.604 < 0.80) |
| K6 | B7v22 0.177 vs B1 0.245 interruptions per success. Reduction 27.8%, CI [8.0, 42.9]%. | >=40% fewer than B1 | FAIL (27.8% < 40%) |
| K7 | B7v22 0.678 vs direct 0.698. Diff -0.020, CI [-0.054, 0.013], McNemar p 0.4531, n=149. Matched-pair response 0.632 vs 0.632 (57 pairs). | >=+5 points over direct | FAIL (-2.0 points) |

The report marks "real-LLM requirement met: no" for all three.

Blockers:
1. K5: pair accuracy is 0.604, below 0.80. The Wilson upper bound is 0.730, so the target is excluded. It falls to 5/24 on the held-out pairs authored by another model.
2. K6: the point reduction is 27.8% and the CI upper bound of 42.9% does not establish 40%. The target is missed.
3. K7: the gate is 2.0 points below direct asking, not +5 above. The CI [-0.054, 0.013] excludes +0.05. The matched-pair response is tied.

Group B does not pass. These misses are reported as measured. They are not tuned away.
