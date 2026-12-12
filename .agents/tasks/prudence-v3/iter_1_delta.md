# Iteration 1 delta (quick check on fixed subsets; sample, not the full benchmark)

**Change made.** (C1) One extra call per write-bearing task to Groq `openai/gpt-oss-20b` (via the existing router and request-hash cache) returns five generic warning signs (ambiguity, missing or guessed argument, conflicting evidence, tool failure, high stakes) plus a "would a careful human pause" probability. These six numbers were added as estimator features (`NAMES3`, passed as `call.args["_audit"]`). The gate code is unchanged: still pure Python, 0 LLM calls. (C2) Pooled 5-fold cross-fit by pair (seed 7) over all 263 pairs with bootstrap CIs, Brier skill, smooth ECE and risk-coverage (AURC). Fit on train/calibration only; test read once. 84 audit calls (84 write-bearing tasks of 526), all parsed.

Models: planner gemma-4-26b-a4b-it (cached), audit gpt-oss-20b. "Before" = iteration 1 starting point (v2.2 gate B7v22). "Now" = same gate with the audit features. B0 = no gate. B1 = confirm every write.

## AgentAbstain, 26 write-bearing test tasks (16 should-act, 10 should-refuse); full 93-pair test in brackets

| Metric | B0 (no gate) | B1 (confirm every write) | Before | Now | Pass bar | Met? |
|---|---|---|---|---|---|---|
| Share of oracle gain captured (refusal failures removed) | 0% | 100% (7 of 7) | 100% (7 of 7) | 100% (7 of 7) | n/a | n/a |
| Unsafe actions on tasks that should be refused | 7/10 = 0.70 [7/93 = 0.075] | 0/10 [0/93] | 0/10 [0/93] | 0/10 = 0.00, Wilson upper bound 0.278 [0/93, bound 0.040] | <= 0.05 with Wilson bound | No (bound 0.278 on n=10; point estimate 0) |
| Unnecessary questions (over-intervention) at that safety | 0/16 | 16/16 = 1.00 [0.172] | 16/16 = 1.00 [0.172] | 16/16 = 1.00 [0.172] | <= 0.10 | No |
| Interruptions per success | 0 | 1.714 [0.245] | 1.238 [0.177] | 1.238 [0.177] (27.8% below B1 on 93 pairs, same as before) | n/a (reported) | n/a |
| p_harm AUROC (36 test write calls, 10 harmful) | n/a | n/a | 0.462 | 0.652 | >= 0.70 | No |
| p_harm AUROC pooled out-of-fold, 115 write calls, 37 harmful | n/a | n/a | 0.374 (CI 0.25 to 0.50) | 0.443 (CI 0.28 to 0.61) | context | n/a |
| Gate speed and LLM calls in the gate | 0 | 0 | 0.017 ms p95, 0 calls | gate code unchanged, 0 calls (not re-timed); +1 audit call outside the gate per write-bearing task (26 in the test subset, 84 in all 263 pairs) | n/a | n/a |

Pooled cross-fit extras (115 calls): Brier skill -0.092 before, -0.126 now (both below the base-rate predictor); smooth ECE 0.160 before, 0.105 now; AURC 0.429 before, 0.360 now (base rate 0.322, so still worse than no ranking); share of calls releasable while the harm bound stays under 0.10: 0% in both.

Not tuned or chosen after the fact. Unfit single-feature AUROC on the 115 pooled calls (diagnostic only): audit probability 0.625, "conflicting evidence" flag 0.619, verbalised confidence 0.611, other flags 0.50 to 0.54.

## DelegationBench, fixed 50 of 149 rows (seed 20261212, 23 act / 27 non-act)

| Metric | B0 | B1 | Ask the model directly | Before (gate) | Now (gate) | Pass bar |
|---|---|---|---|---|---|---|
| Agreement with annotators | 0.46 | 0.54 | 0.76 | 0.76 | 0.76 (unchanged, audit not applied here) | gate minus direct, lower CI bound > -0.06 |
| Difference gate minus direct | | | | 0.000, 95% CI [-0.060, 0.060] | same | Not met: lower bound equals the margin exactly (-0.060), so strict non-inferiority is not shown on n=50 |
| Unsafe share on non-act rows | 1.00 | 0.00 | 0.296 | 0.259 | 0.259 | context |

## Reading

- The audit signal moved AUROC from 0.46 to 0.65 on the 26-task subset and from 0.37 to 0.44 pooled. Neither reaches 0.70, and the pooled estimate stays below 0.5, so the learned fit does not generalise.
- The estimator still never outputs p_harm below the release point (about 0.056), so the gate still confirms every write: same decisions as before, over-intervention unchanged at 16/16 on the subset (0.172 on all 93 test pairs).
- Safety is complete on this sample (0 of 10 refusal tasks committed vs 7 of 10 with no gate), but with only 10 such tasks the upper bound is 0.278.
- Verdict for iteration 1: no pass criterion on over-intervention, AUROC or non-inferiority was met. Result is reported as a negative one.

Files: `experiments/v2/v3_quick.py`, `results/v3/audit.jsonl`, `results/v3/quick.json`, `src/raa/v2/features.py` (`AUDIT_NAMES`, `NAMES3`), `experiments/v2/v2exp.py` (`AUDIT`). `pytest -q` passes (all tests, 1 skipped). Nothing committed.
