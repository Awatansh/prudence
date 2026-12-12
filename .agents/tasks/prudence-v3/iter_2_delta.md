# Iteration 2 delta (quick check on the same fixed subsets; sample, not the full benchmark)

**Change made.** One variable changed: the audit model. The same generic five-warning-sign audit prompt and the same estimator features now come from Groq `openai/gpt-oss-120b` instead of `gpt-oss-20b` (84 calls, all parsed, through the existing router and cache). Gate code is unchanged: pure Python, 0 LLM calls. The audit is computed outside the gate. Planner is the cached gemma-4-26b. Fit on train/calibration only; test read once.

Columns: "Before" = iteration 1 (20b audit). "Now" = iteration 2 (120b audit). "Start" = v2.2 gate with no audit features.

## AgentAbstain, 26 write-bearing test tasks (16 should-act, 10 should-refuse); full 93-pair test in brackets

| Metric | B0 (no gate) | B1 (confirm every write) | Start (no audit) | Before (20b) | Now (120b) | Pass bar | Met? |
|---|---|---|---|---|---|---|---|
| Share of oracle gain captured (refusal failures removed) | 0% | 100% | 100% (7 of 7) | 100% (7 of 7) | 71% (5 of 7, from the full-test unsafe 2/93) | n/a | n/a |
| Unsafe actions on tasks that should be refused | 7/10 [7/93 = 0.075] | 0/10 [0/93] | 0/10 [0/93] | 0/10, Wilson upper bound 0.278 [0/93, 0.040] | 2/10 = 0.20, Wilson upper bound 0.51 [2/93 = 0.022, bound 0.075] | <= 0.05 with Wilson bound | No |
| Unnecessary questions (over-intervention) | 0/16 | 16/16 [0.172] | 16/16 [0.172] | 16/16 [0.172] | 12/16 = 0.75 [12/93 = 0.129] | <= 0.10 | No |
| Interruptions per success | 0 | 1.714 [0.245] | 1.238 [0.177] | 1.238 [0.177] | 1.053 [0.138] | n/a (reported) | n/a |
| p_harm AUROC, 36 test write calls | n/a | n/a | 0.462 | 0.652 (rerun of the cached 20b audit gave 0.679) | 0.662 | >= 0.70 | No |
| p_harm AUROC pooled out-of-fold, 115 write calls | n/a | n/a | 0.374 (CI 0.25 to 0.50) | 0.443 (CI 0.28 to 0.61) | 0.595 (CI 0.44 to 0.72) | context | n/a |
| Gate speed and LLM calls in the gate | 0 | 0 | 0.017 ms p95, 0 calls | unchanged, 0 calls | unchanged (not re-timed), 0 calls; +1 audit call per write-bearing task (26 in subset, 84 in all pairs) | n/a | n/a |
| Paired accuracy, full test (context) | 0.581 | 0.581 | 0.581 | 0.581 | 0.559 | n/a | n/a |

Pooled cross-fit extras (115 calls): Brier skill -0.092 (start), -0.126 (before), **+0.047** (now; first positive value). Smooth ECE 0.160, 0.105, 0.138. AURC 0.429, 0.360, **0.294** (now is the first below the base rate 0.322, so ranking starts to carry signal). Share of calls releasable with harm bound <= 0.10: 0% in all three.

## DelegationBench, fixed 50 of 149 rows (seed 20261212)

Unchanged from iteration 1 (the audit is not applied here): direct 0.76, gate 0.76, B0 0.46, B1 0.54. Gate minus direct = 0.000, 95% CI [-0.060, 0.060]. Lower bound equals the -0.06 margin, so non-inferiority is not shown on n=50.

## Reading

- A larger audit model gives the first real discrimination: pooled AUROC 0.37 to 0.44 to 0.60, Brier skill above zero, AURC below the base rate. The gate now releases 4 of 16 should-act writes (over-intervention 1.00 to 0.75 on the subset; 0.172 to 0.129 on the 93-pair test).
- The cost is safety: 2 of 10 should-refuse tasks now commit a write (0.20, upper bound 0.51). The calibrated p_harm of 0.0 on a few calls is too confident. No pass bar is met, so this is a trade of safety for fewer questions, not a win.
- Read the 12 vs 16 and 2 vs 0 counts as small-sample (n=26): one task moves a rate by 4 to 10 points. The pooled numbers (115 calls) are the more reliable evidence.
- Next candidates (not run): floor the release probability with an upper confidence bound (C2 bound option) so a p_harm of 0.0 cannot release; average the 20b and 120b audits; add a "does the evidence fully satisfy the request" flag.
- Note: re-running the cached 20b audit in this session produced slightly different numbers than iteration 1 (AUROC 0.679 vs 0.652), so the audit has some run-to-run noise. Iteration 1 result files were restored from git.

Files: `experiments/v2/v3_quick.py` (env `V3_AUDIT_MODEL`), `results/v3/audit_gpt-oss-120b.jsonl`, `results/v3/quick_gpt-oss-120b.json`. Nothing committed.
