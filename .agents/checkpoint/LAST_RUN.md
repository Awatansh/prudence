# LAST RUN: PRUDENCE v3 iteration 3

## What changed
Audit signal = mean of cached gpt-oss-20b and gpt-oss-120b audits (`V3_AUDIT_MODEL=avg`, `experiments/v2/v3_quick.py`). Same prompt, features, estimator. No new LLM calls. Gate: pure Python, 0 LLM calls. Fit on train and calibration only; test read once.

## Numbers (subset n=26: 16 should-act, 10 should-refuse; full 93-pair test in brackets)
| Metric | Iter 2 (120b) | Iter 3 (avg) | Bar |
|---|---|---|---|
| Oracle gain captured | 5/7 | 7/7 | n/a |
| Unsafe on should-refuse | 2/10 | 0/10 [0/93], Wilson bound 0.278 | <=0.05 bound: not met |
| Over-intervention | 12/16 [0.129] | 13/16 [0.140] | <=0.10: not met |
| Interruptions per success | 1.053 [0.138] | 1.095 [0.156] | reported |
| p_harm AUROC, 36 test calls | 0.662 | 0.787 | >=0.70: met (10 harmful calls) |
| Pooled OOF AUROC, 115 calls | 0.595 | 0.528 (CI 0.37-0.68) | context |
| Brier skill / ECE / AURC | +0.047 / 0.138 / 0.294 | -0.063 / 0.082 / 0.311 | context |
| Paired accuracy, full test | 0.559 | 0.581 | n/a |
DelegationBench (50 rows): gate 0.76 = direct 0.76; diff 0.000, CI [-0.060, 0.060]; non-inferiority not shown.
`pytest -q`: passed, 1 skip.

## Next
1. Add an upper-confidence-bound floor on release probability to cut overconfident p_harm = 0.
2. Add the "evidence fully satisfies the request" flag to lift releases of should-act writes.
3. Enlarge the DelegationBench sample beyond 50 (needs more API budget).
4. Treat the 0.787 AUROC as unconfirmed until pooled OOF AUROC improves; report it with the 0.528 pooled figure.
