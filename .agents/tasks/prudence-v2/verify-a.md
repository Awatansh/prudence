# Verify A: K1-K4 (independent re-run)

Re-ran `python experiments/v2/report.py --kpi K1..K4` myself on HEAD 072ee92. Measured values:

| KPI | Measured | Target | Result |
|---|---|---|---|
| K1 | gemma-4-26b: B7v22 0.581 vs B0 0.527, diff +0.054, CI [0.011, 0.108], n=93 | >= +0.10 with CI excluding 0, two models | FAIL. Diff is half the target. Oracle ceiling is also 0.054, so the gate cannot reach +0.10 on this model. Only one model measured. |
| K2 | gemma-4-26b: single split 0/93, Wilson upper 0.040; 100 re-split CRC mean 0.003; all-task 0.000 | <= 0.10 | Numerically met for one model, but the report marks it FAIL because the real-LLM requirement (two KPI models) is not met. The simulated user declines every CONFIRM on abstain tasks, which inflates safety. |
| K3 | act-success change 0.000; over-intervention +0.172, CI [0.097, 0.258] | success drop <= 0.05, over-intervention rise <= 0.10 | FAIL. Over-intervention is above the cap. |
| K4 | not measured. No complete live tau2 B0/B7 run exists. | pass-rate non-inferior (5 points), unauthorised writes at least 50% lower | FAIL. Daily request caps stopped the runs. |

The KPI group does not pass. No measured KPI meets its target with the required evidence. The shortfalls are reported honestly in the report output and were not tuned.
