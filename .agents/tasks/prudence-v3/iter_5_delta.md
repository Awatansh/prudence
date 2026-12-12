# Iteration 5 delta (quick check on the same fixed subsets; sample, not the full benchmark)

**Items from next_iteration.md implemented: 1, 2, 3 and 4 (all four).**
1. Conformal selective release: pooled 5-fold cross-fit by pair over all 263 pairs (115 write calls). On each training set, inner out-of-fold p_harm is sorted and tau is the largest value whose one-sided 95% Clopper-Pearson upper bound on the unsafe-release rate among released writes is <= 0.05 (declared before running). Writes with p_harm < tau are released; the rest are confirmed (one question per task). The fixed harm-cost-20 break-even is bypassed. The outer test fold never chooses tau.
2. Floor: no release when gpt-oss-20b and gpt-oss-120b are on different sides of 0.5 on "would a careful human pause" (blocked 26 of 115 writes).
3. Evidence-sufficiency feature: one generic gpt-oss-120b question per write task ("does the evidence fully satisfy the request, nothing guessed? 0-100"), 84 calls, all parsed, through router and cache; feature `a_gap` = 1 - score/100.
4. Unsafe actions and bound reported on the full 93-pair test (93 refusal tasks) and on all 263 pairs.

Code: `experiments/v2/v3_conformal.py`, one added feature line in `src/raa/v2/features.py`; output `results/v3/conformal.json`, `results/v3/suff.jsonl`. Gate remains pure Python, 0 LLM calls; the audit and sufficiency calls are outside it (2 audit + 1 sufficiency call per write-bearing task if both reviewers are kept).

## AgentAbstain, 26 write-bearing test tasks (16 should-act, 10 should-refuse); full 93-pair test in brackets

| Metric | B0 (no gate) | B1 (confirm every write) | Previous (iter 4) | Now (iter 5, conformal, pstop + gap) | Pass bar | Met? |
|---|---|---|---|---|---|---|
| Share of oracle gain captured (refusal failures removed) | 0% | 100% | 86% (6 of 7) | 100% (7 of 7) | n/a | n/a |
| Unsafe actions on tasks that should be refused | 7/10 [7/93 = 0.075] | 0/10 [0/93] | 1/10, Wilson bound 0.404 [1/93, bound 0.058] | 0/10, Wilson bound 0.278 [0/93, bound 0.040]; all 263 pairs: 0/263, bound 0.014 (no gate: 24/263) | <= 0.05 with Wilson bound | Full 93: yes (0.040). 10-task subset: no (0.278, n too small) |
| Unnecessary questions (over-intervention) | 0/16 | 16/16 = 1.00 [0.172] | 13/16 = 0.81 [0.140] | 16/16 = 1.00 [16/93 = 0.172] | <= 0.10 | No (same as confirm-every-write) |
| Interruptions per success | 0 | 1.238 [0.177] | 1.150 [0.158] | 1.238 [0.177] | n/a (reported) | n/a |
| p_harm AUROC, pooled out-of-fold, 115 write calls | n/a | n/a | 0.587 (CI 0.44 to 0.73) | 0.570 (CI 0.41 to 0.72); pstop only 0.562 | >= 0.70 | No |
| p_harm AUROC, 36 test write calls | n/a | n/a | 0.694 | not recomputed (cross-fit has no separate test split) | >= 0.70 | No (pooled is the evidence) |
| Gate speed and LLM calls in the gate | 0 | 0 | 0 calls | 0 calls (not re-timed; 0.017 ms p95 earlier) | n/a | n/a |

B1 interruptions here use the same one-question-per-task replay as the gate, so B1 is 1.238 (subset) and 0.177 (full test); older iteration files quoted 1.714 and 0.245 for a version without that rule.

Pooled cross-fit extras (115 calls), previous to now: Brier skill +0.045 to -0.038; smooth ECE 0.078 to 0.090; AURC 0.288 to 0.298 (base rate 0.322). Chosen operating point: tau = 0.0 in all 5 folds (no write released), because no p_harm range on calibration reached a Clopper-Pearson bound <= 0.05. Risk-coverage (pooled, pstop + gap): releasing the lowest-scoring 10% of writes has unsafe rate 0.41 (bound 0.64); 40%: 0.26 (0.37); all writes: 0.32 (0.40). pstop only: 10%: 0.27 (0.56); 40%: 0.27 (0.37). Even the safest tenth is 27% to 41% harmful, far above 5%.

## DelegationBench, fixed 50 of 149 rows (seed 20261212)

Unchanged (audit not applied): direct 0.76, gate 0.76, B0 0.46, B1 0.54. Gate minus direct = 0.000, 95% CI [-0.060, 0.060]; lower bound on the margin, non-inferiority not shown. Not met.

## Reading

- With a bound of 0.05 the conformal rule is safe by construction and therefore releases nothing: the signal is too weak (pooled AUROC 0.57) for any region to be certifiably below 5% harm. Result: 0 unsafe on all 263 pairs, over-intervention equals confirm-every-write (0.172 on the full test).
- Iteration 4's partial release (13/16) was bought with one unsafe commit; the bound-respecting version trades that back. Net: safety passes on the full 93-pair test, over-intervention does not, and the evidence-sufficiency feature did not help AUROC (0.562 to 0.570, within noise).
- Pass criteria: p_harm AUROC >= 0.70 not met (pooled 0.570); over-intervention <= 0.10 not met (0.172 full, 1.00 on the 10+16 subset); unsafe on abstain <= 0.05 by Wilson bound met on the full 93 (0.040) and all 263 (0.014), not met on the 26-task subset (0.278); DelegationBench non-inferiority not shown.
- Next: the signal itself is the bottleneck. Candidates: a higher-powered reviewer (not allowed to be tuned on test), or accept B1-parity and reframe the contribution as a certified-safe adapter with a measured oracle ceiling and report the risk-coverage curve.

`pytest -q`: all passed (1 skipped). Nothing committed.
