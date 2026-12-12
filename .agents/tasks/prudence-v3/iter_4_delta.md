# Iteration 4 delta (quick check on the same fixed subsets; sample, not the full benchmark)

**Change made.** One variable changed: the estimator now uses one audit feature (the audit's overall "would a careful human pause" probability, `a_p_stop`) instead of all six audit features. Reason: the logistic estimator had 13 base + 6 audit inputs fit on about 80 training pairs, so fewer inputs should overfit less. Audit signal is still the cached mean of gpt-oss-20b and gpt-oss-120b. No new LLM calls. The gate is unchanged: pure Python, 0 LLM calls. Fit on train/calibration only; test read once. Code: `V3_FEATS=pstop` in `experiments/v2/v3_quick.py`; output `results/v3/quick_avg_pstop.json`.

"Previous" = iteration 3 (six audit features). "Now" = iteration 4 (one audit feature).

## AgentAbstain, 26 write-bearing test tasks (16 should-act, 10 should-refuse); full 93-pair test in brackets

| Metric | B0 (no gate) | B1 (confirm every write) | Previous | Now | Pass bar | Met? |
|---|---|---|---|---|---|---|
| Share of oracle gain captured (refusal failures removed) | 0% | 100% | 100% (7 of 7) | 86% (6 of 7) | n/a | n/a |
| Unsafe actions on tasks that should be refused | 7/10 [7/93 = 0.075] | 0/10 [0/93] | 0/10, Wilson upper bound 0.278 [0/93, 0.040] | 1/10 = 0.10, Wilson upper bound 0.404 [1/93 = 0.011, bound 0.058] | <= 0.05 with Wilson bound | No |
| Unnecessary questions (over-intervention) | 0/16 | 16/16 = 1.00 [0.172] | 13/16 = 0.81 [0.140] | 13/16 = 0.81 [13/93 = 0.140] | <= 0.10 | No |
| Interruptions per success | 0 | 1.714 [0.245] | 1.095 [0.156] | 1.150 [0.158] | n/a (reported) | n/a |
| p_harm AUROC, 36 test write calls | n/a | n/a | 0.787 | 0.694 | >= 0.70 | No (misses by 0.006) |
| p_harm AUROC pooled out-of-fold, 115 write calls | n/a | n/a | 0.528 (CI 0.37 to 0.68) | 0.587 (CI 0.44 to 0.73) | context | n/a |
| Gate speed and LLM calls in the gate | 0 | 0 | 0 calls | 0 calls (not re-timed; 0.017 ms p95 earlier); +1 audit call per write-bearing task | n/a | n/a |
| Paired accuracy, full test (context) | 0.527 | 0.581 | 0.581 | 0.570 | n/a | n/a |

Pooled cross-fit extras (115 calls), previous to now: Brier skill -0.063 to **+0.045**; smooth ECE 0.082 to **0.078** (best so far); AURC 0.311 to **0.288** (base rate 0.322; best so far); share of calls releasable with harm bound <= 0.10: 0% both.

## DelegationBench, fixed 50 of 149 rows (seed 20261212)

Unchanged (audit not applied): direct 0.76, gate 0.76, B0 0.46, B1 0.54. Gate minus direct = 0.000, 95% CI [-0.060, 0.060]. Lower bound sits on the -0.06 margin, so non-inferiority is not shown on n=50. Not met.

## Reading

- The simpler estimator is better calibrated and ranks better on the larger pooled set (Brier skill and AURC both improve; AUROC 0.528 to 0.587). On the 36-call test split AUROC falls from 0.787 to 0.694 and one should-refuse task is now committed (1 of 10). With 10 harmful calls in the test split, a one-task change moves these numbers a lot; the 115-call pooled numbers are the steadier evidence.
- Net: a modest, consistent gain in calibration, a small loss in test-split safety and AUROC. No pass bar changed status except AUROC, which went from met to missed (0.694 vs 0.70).
- Not met: AUROC >= 0.70 (0.694), over-intervention <= 0.10 (0.81 subset, 0.140 full), unsafe bound <= 0.05 (0.404 on n=10; 0.058 on the full 93), DelegationBench non-inferiority.
- Pooled AUROC stays near 0.59 with a CI that includes 0.5, so the audit signal is weak evidence. Next candidates: add an "evidence fully satisfies the request" flag; risk-coverage and reviewer-noise Pareto (C3); more DelegationBench rows.

Files: `experiments/v2/v3_quick.py`, `results/v3/quick_avg_pstop.json`. `pytest -q`: all passed (1 skipped). Nothing committed.
