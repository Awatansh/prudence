# RUN_STATE (wrap-up checkpoint, 2026-12-11 late evening IST)

All background jobs were stopped on user order. Every finished LLM call is in the request-hash cache
(`results/v2/cache/`, git-ignored, kept on disk) and every finished item is a line in `results/v2/llm/<bench>/<model>.jsonl`
(committed). Re-running a command below skips finished items and replays cached calls for free.

## Jobs

| Model | Benchmark | Done / planned | Observed rate | State | Resume command (repo root, PowerShell) |
|---|---|---|---|---|---|
| gemma-4-26b-a4b-it | AgentAbstain planner | 526 / 526 | ~2.5 tasks/min (16k input TPM) | complete, v2.1 + v2.2 test replays done | none |
| gemma-4-26b-a4b-it | DelegationBench | 149 / 149 | | complete, replayed | none |
| gemma-4-26b-a4b-it | pairs (LLM-chooses) | 96 / 96 | | complete, replayed | none |
| gemma-4-31b-it | AgentAbstain planner | 439 / 526 | ~2 tasks/min | stopped; aa_exec + calibration done for the 439 (218 pairs); tagged v2.2-freeze-gemma-4-31b-it but NOT replayed | `powershell -File experiments/v2/llm_queue.ps1 gemma-4-31b-it 8 "agentabstain delegationbench"` then `$env:PYTHONUTF8=1; external\venv-aa\Scripts\python.exe experiments/v2/llm_agent.py aa_exec gemma-4-31b-it 4` |
| gemma-4-31b-it | DelegationBench | 0 / 149 | | not started | in the queue command above |
| gemma-4-31b-it | pairs | 96 / 96 | | complete | none |
| openai/gpt-oss-120b (Groq, "strong hosted") | AgentAbstain planner, pre-declared 110-pair subset | 62 / 220 tasks | ~1.3 tasks/min (Groq 8,000 TPM) | stopped | `powershell -File experiments/v2/llm_queue.ps1 openai/gpt-oss-120b 4 "agentabstain delegationbench pairs" 110` |
| openai/gpt-oss-20b (Groq, "small open") | same | 66 / 220 tasks | ~1.3 tasks/min | stopped | `powershell -File experiments/v2/llm_queue.ps1 openai/gpt-oss-20b 4 "agentabstain delegationbench pairs" 110` |
| tau2 airline live, agent gemma-4-26b, user gemma-4-31b | K4, B0 then B7 then B1, 20 tasks x 1 trial | 0 / 60 sims (live3_* save dirs, task 2 was in progress) | ~0 (TPM thrash) | stopped | `powershell -File experiments/v2/tau2_live.ps1 1` (uses --auto-resume), then `external\venv-tau2\Scripts\python experiments\v2\tau2_collect.py 1` |

After a planner log completes, for each model M:
1. `$env:PYTHONUTF8=1; external\venv-aa\Scripts\python.exe experiments/v2/llm_agent.py aa_exec M 4`
2. `python experiments/v2/calibrate.py --fit --model M`
3. commit logs + `experiments/v2/configs/calibration_<M with / as _>.json`, then `git tag v2.2-freeze-M`
4. `python experiments/v2/run.py --frozen --bench agentabstain --model M` (and `--bench delegationbench`, `--bench pairs`, `--bench razavi`)
5. `python experiments/v2/calibrate.py --resplits 100 --model M`
6. `python experiments/v2/report.py --all`, then `python experiments/v2/repro_check.py` after committing.

## Router config (src/raa/v2/router.py)

- Routes per model, same model only (never falls back to a different model): gpt-oss-120b = groq, then cerebras; gpt-oss-20b = groq;
  qwen3.8-27b = groq, then cerebras; gemma-4-26b/31b = gemini.
- Per-route sliding-minute budget: groq 28 rpm / 7,600 tpm; cerebras 28 / 60,000; gemini 28 / 15,000. Waits when spent.
- 429 per minute: honours "try again in Xs", else 5 s x attempt (cap 60 s), up to 40 retries. Per-day 429 or 402: route marked dead, next route.
- Cache: `raa.v2.llm_cache.CachedLLM`, key sha256(model, temperature, seed, system, user); entries store model, route (provider, provider model id), date.
- Keys come from `.env` via `raa.llm._load_dotenv`; never printed or logged.

## Provider limits seen (429 / 402)

- gemini-3.1-flash-lite and gemini-3.5-flash-lite (= gemini-flash-lite-latest): 500 requests/day (hit). gemini-3.6-flash (= gemini-3.5-flash): 20/day (hit).
- Gemma 4 26B / 31B on Gemini API: 16,000 input tokens/minute (constant 429 retries; no daily cap hit).
- Groq gpt-oss-120b / gpt-oss-20b / qwen3.8-27b: 1,000 requests/day, 8,000 tokens/minute per model (headers). No Llama 3.3 70B / 8B on this key.
- Cerebras: 402 payment required for every listed model (gpt-oss-120b, qwen-3.8-27b, inkling-2-small).
- Evidence: results/v2/quota_2026-12-11.json; stderr logs results/v2/llm/*.err (git-ignored, kept on disk).

## Technique changes

Made (designed on gemma-4-26b train/calibration splits only, frozen in frozen.yaml `v22`, tags v2.2-freeze-<model>):
- B7v22 plan-level confirmation (one confirmation per episode). gemma-26b test: interruptions/success 0.245 -> 0.177 (27.8% vs B1, target 40%).
- Risk-budget release threshold tau (CRC bound on cal, then minimum declared cost). Cal picked tau = 0 (releasing costs more harm than it saves), so it changed nothing.
- `read_fail` feature (share of failed reads) in the logistic estimator: no effect on gemma-26b test.
- DelegationBench guard (gate can only turn the model's own ACT into a question): agreement 0.678 vs direct 0.698 (diff -0.020, CI [-0.054, 0.013]); v2.1 B7 was 0.584.
Not changed: pairs/N1 rule (held-out pairs 5/24 shows the "only the user knows" regex does not generalise); costs; alpha.

Measured limits: K1 on gemma-26b cannot reach +0.10 with any gate: oracle UB - B0 = 0.054 (gates only remove calls).

## Open decisions

- Whether gpt-oss-20b (21B MoE, 3.6B active) is acceptable as the "small open-weight" model (no 8B model on the Groq key).
- Whether a 110-pair AgentAbstain subset is acceptable for the router models (Groq 1,000 requests/day).
- tau2 K4 needs an agent model with >= ~10k tokens per request and high TPM; Groq's 8k TPM rejects the airline prompt size, Gemma's 16k TPM thrashes.

## Next steps, in order

1. Resume gpt-oss-120b and gpt-oss-20b queues (about 2.5 h each in parallel), then steps 1-6 above for both.
2. Resume gemma-31b AgentAbstain + DelegationBench, then steps 1-6.
3. tau2: run with concurrency 1 when no other job uses gemma-26b/31b; collect; regenerate report.
4. Update docs/NOVELTY.md (still the v1 doc; v2 claims in docs/NOVELTY_V2.md) with final numbers, related work found 2026-12-11:
   PROUR "Clarify the User or Verify the World?" arXiv 2609.32255 (overlaps N1), "Oversight Has a Capacity" arXiv 2606.08919 (overlaps N2 leaky reviewer),
   "What LLM Agents See and What Users Say" arXiv 2611.17639, CASEL 2610.36570, Role-Stratified CRC 2607.24343.
5. Run repro_check.py and the independent verifier loop.
