# LAST_RUN (v3 iteration 2)

## What changed
- Audit model switched from Groq gpt-oss-20b to openai/gpt-oss-120b. Prompt, features and gate code are the same; the gate makes 0 LLM calls. 84 of 84 audit calls parsed.
- `experiments/v2/v3_quick.py` reads the model from env `V3_AUDIT_MODEL`.
- Outputs: results/v3/audit_gpt-oss-120b.jsonl, results/v3/quick_gpt-oss-120b.json, .agents/tasks/prudence-v3/iter_2_delta.md. Iteration 1 result files kept as committed.

## Numbers (AgentAbstain subset of 26 write-bearing test tasks; iter 1 then iter 2)
- Oracle gain captured: 100% to 71% (5 of 7).
- Unsafe on abstain: 0 of 10 to 2 of 10 (Wilson bound 0.278 to 0.51; bar 0.05, not met). Full test 0 of 93 to 2 of 93.
- Over-intervention: 16 of 16 to 12 of 16 (full test 0.172 to 0.129; bar 0.10, not met).
- Interruptions per success: 1.238 to 1.053 (full test 0.177 to 0.138).
- p_harm AUROC, 36 test calls: 0.652 to 0.662 (bar 0.70, not met). Pooled out-of-fold, 115 calls: 0.443 to 0.595.
- Brier skill -0.126 to +0.047; AURC 0.360 to 0.294 (no-ranking 0.322).
- DelegationBench (50 rows): gate 0.76 = direct 0.76, CI [-0.060, 0.060].
- Tests: pytest -q no failures, no summary line printed.

## Next
1. Cap release probability with an upper confidence bound so p_harm 0.0 cannot release a write.
2. Try averaging the 20b and 120b audits (audit run-to-run noise is about 0.03 AUROC).
3. Try a "evidence fully satisfies the request" flag.
4. More should-refuse tasks are needed; n=10 cannot show a bound under 0.05. Then DelegationBench audit and report generation.

## Blockers
- Small n on should-refuse tasks. Groq quotas as in RUN_STATE.md.
