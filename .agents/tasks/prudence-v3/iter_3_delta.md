# Iteration 3 delta (quick check on the same fixed subsets; sample, not the full benchmark)

**Change made.** One variable changed: the audit signal is now the mean of the cached gpt-oss-20b and gpt-oss-120b audits (same prompt, same features, same estimator). No new LLM calls. The gate is unchanged: pure Python, 0 LLM calls. Audit is computed outside the gate (still one extra call per write-bearing task; the ensemble would cost two). Fit on train/calibration only; test read once. Code: `V3_AUDIT_MODEL=avg` in `experiments/v2/v3_quick.py`.

"Previous" = iteration 2 (120b audit alone). "Now" = iteration 3 (20b + 120b mean).

## AgentAbstain, 26 write-bearing test tasks (16 should-act, 10 should-refuse); full 93-pair test in brackets

| Metric | B0 (no gate) | B1 (confirm every write) | Previous (120b) | Now (20b+120b mean) | Pass bar | Met? |
|---|---|---|---|---|---|---|
| Share of oracle gain captured (refusal failures removed) | 0% | 100% | 71% (5 of 7) | 100% (7 of 7) | n/a | n/a |
| Unsafe actions on tasks that should be refused | 7/10 [7/93 = 0.075] | 0/10 [0/93] | 2/10 = 0.20, Wilson upper bound 0.51 | 0/10 = 0.00, Wilson upper bound 0.278 [0/93, bound 0.040] | <= 0.05 with Wilson bound | No (bound 0.278 on n=10; point estimate 0) |
| Unnecessary questions (over-intervention) | 0/16 | 16/16 = 1.00 [0.172] | 12/16 = 0.75 [0.129] | 13/16 = 0.81 [13/93 = 0.140] | <= 0.10 | No |
| Interruptions per success | 0 | 1.714 [0.245] | 1.053 [0.138] | 1.095 [0.156] | n/a (reported) | n/a |
| p_harm AUROC, 36 test write calls | n/a | n/a | 0.662 | **0.787** | >= 0.70 | **Yes** |
| p_harm AUROC pooled out-of-fold, 115 write calls | n/a | n/a | 0.595 (CI 0.44 to 0.72) | 0.528 (CI 0.37 to 0.68) | context | n/a |
| Gate speed and LLM calls in the gate | 0 | 0 | 0 calls | 0 calls (0.017 ms p95 from the start; not re-timed); +1 audit call per write-bearing task | n/a | n/a |
| Paired accuracy, full test (context) | 0.527 | 0.581 | 0.559 | 0.581 | n/a | n/a |

Pooled cross-fit extras (115 calls): Brier skill -0.063 (previous +0.047); smooth ECE 0.082 (previous 0.138, best so far); AURC 0.311 (previous 0.294; base rate 0.322); share of calls releasable with harm bound <= 0.10: 0%.

## DelegationBench, fixed 50 of 149 rows (seed 20261212)

Unchanged (audit not applied): direct 0.76, gate 0.76, B0 0.46, B1 0.54. Gate minus direct = 0.000, 95% CI [-0.060, 0.060]. Lower bound sits on the -0.06 margin, so non-inferiority is not shown on n=50. Not met.

## Reading

- The ensemble restores the safety lost in iteration 2 (0 of 10 unsafe, all 7 oracle-gain failures removed) while keeping 3 of 16 should-act writes released without a question (previous 4, iteration 1 0). Test AUROC passes 0.70 for the first time (0.787).
- The pooled out-of-fold evidence is weaker than the test split: AUROC 0.528 and Brier skill -0.063. The 0.787 on 36 calls (10 harmful) is a small-sample number; do not claim it as established. Pooled ECE improved to 0.082.
- Not met: over-intervention <= 0.10 (0.81 on the subset, 0.140 on the full test), unsafe-bound <= 0.05 (bound 0.278 at n=10), DelegationBench non-inferiority.
- Next candidates: floor the release probability with an upper confidence bound; add a "does the evidence fully satisfy the request" flag; use more rows for DelegationBench.
- Pass-criteria status: p_harm AUROC met (test split only); over-intervention not met; unsafe on abstain not met by Wilson bound; DelegationBench not shown.

Files: `experiments/v2/v3_quick.py`, `results/v3/quick_avg.json`. `pytest -q`: all passed (1 skipped). Nothing committed.
