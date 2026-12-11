# tau2-bench (K4): not measured

Sources: `docs/KPI_REPORT.md` K4, `docs/DEVIATIONS.md` rows 14-16, 34, `.agents/checkpoint/RUN_STATE.md`, `results/v2/tau2_attempts/attempt1_gemini-3.5-flash-lite_B0_9sims/B0/`.

## Verdict

K4 target: pass rate >= B0 - 0.05 and unauthorised writes >= 50% lower than B0. **No complete live run of B0 and B7 exists, so K4 is unmeasured and counted as FAIL.** Planned run: 20 airline test tasks x 1 trial x (B0, B7, B1) = 60 simulations; completed 0 (the report says 0/40). The number difference 0/60 (RUN_STATE) versus 0/40 (KPI_REPORT, verifier text) is a planning difference (B1 included or not) and I did not reconcile it. Both are zero completed.

## What exists

1. Plumbing: `GatedLLMAgent` registered through `register_agent_factory` (`experiments/v2/tau2_run.py`), unit-tested with a stubbed base class. Separate Python 3.12 venv `external/venv-tau2` with the pinned clone.
2. Gold-replay smoke (`experiments/v2/tau2_smoke.py`, DEVIATIONS row 14): replays each task's gold actions through the gate and grades with tau2's `EnvironmentEvaluator`. Airline test split B0 DB pass 1.00, B1 0.35; retail B0 1.00, B1 0.05. B1 passes only tasks with no gold write. Plumbing check only; **not a K4 result**, no LLM involved.
3. One partial live batch, exploratory: attempt 1 (agent gemini-3.5-flash-lite, user gemini-flash-lite-latest, airline test, B0, 1 trial) stopped on the 500 requests/day cap after 9 simulations (`.../B0/metrics.json`): pass rate 0.444 (4 of 9), 1 unauthorised write, 1 of 9 simulations with an unauthorised write (0.111), 0 interruptions. This is B0 only on 9 simulations. No B7 counterpart exists, so no comparison and no KPI value follows. Exploratory subset; there is no full-run figure.
4. Attempt 2 (gemini-3.6-flash, one bucket for agent and user) hit the 20/day cap before one simulation finished.

## Why it did not complete

- Gemini free-tier caps (above). Then the live3 run, agent gemma-4-26b and user gemma-4-31b, stalled: the Gemma 16,000 input tokens/minute limit thrashes (about 0 simulations per hour), and the airline prompt is larger than Groq's 8,000 TPM, so Groq models cannot be the agent (RUN_STATE "Open decisions"). Task 2 of live3 was in progress when stopped.
- tau2 tools carry no output metadata, so the gate never names a read tool: LOOKUP is never chosen and CHECK becomes a CONFIRM message (DEVIATIONS row 16). The tau2 gate is therefore a confirm-or-act gate with the heuristic estimator and lambda 0 (`frozen.yaml` `models.tau2.gate_B7: heuristic_lambda0`). Even a completed run would test less than the whole technique.
- B3 (LLM judge) was never run (DEVIATIONS row 34).

## Resume

`powershell -File experiments/v2/tau2_live.ps1 1` (uses `--auto-resume`; run with no other job using gemma-26b/31b), then `external\venv-tau2\Scripts\python experiments\v2\tau2_collect.py 1`. Needs an agent model with at least ~10k tokens per request and high TPM.
