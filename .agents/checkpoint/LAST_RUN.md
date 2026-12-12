# LAST_RUN (v3 iteration 1)

## What changed
- One audit call per write-bearing task to Groq openai/gpt-oss-20b (router and cache) returns five warning flags (ambiguity, missing or guessed argument, conflicting evidence, tool failure, high stakes) and a "careful human would pause" probability. Six new features in the logistic estimator.
- Files: `AUDIT_NAMES`, `NAMES3` in src/raa/v2/features.py; `AUDIT` dict in experiments/v2/v2exp.py; new experiments/v2/v3_quick.py. Gate code unchanged.
- Outputs: results/v3/audit.jsonl (84 calls, all parsed), results/v3/quick.json, .agents/tasks/prudence-v3/iter_1_delta.md.

## Numbers (AgentAbstain, 26 write-bearing test tasks; v2.2 before, v3 now)
- p_harm AUROC (36 test calls): 0.462 to 0.652 (bar 0.70, not met). Pooled out-of-fold, 115 calls: 0.374 to 0.443.
- Unsafe on abstain: 0 of 10 both; Wilson bound 0.278 (bar 0.05, not met). Full test 0 of 93, bound 0.040.
- Over-intervention: 16 of 16 both (0.172 full test; bar 0.10, not met).
- Interruptions per success: 1.238 both, 27.8% below confirm-every-write.
- ECE 0.160 to 0.105; AURC 0.429 to 0.360 (no-ranking 0.322); Brier skill -0.092 to -0.126.
- DelegationBench (50 rows): gate 0.76 = direct 0.76, CI [-0.060, 0.060]; unsafe share 0.259 vs 0.296.
- Tests: pytest -q passes, 1 skipped.

## Next
1. The estimator never releases a write. Options: stronger or more independent signal than a same-family LLM audit, or reframe the claim around interruptions and safety rather than over-intervention. Decide before the next iteration.
2. Apply the audit to DelegationBench and run the C3 reviewer-noise sweep.
3. Need more should-refuse tasks: n=10 cannot give a Wilson bound under 0.05.
4. Then report generation from the checkpoint docs.

## Blockers
- Small n on should-refuse tasks. Groq quotas as in RUN_STATE.md.
