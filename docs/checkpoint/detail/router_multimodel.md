# Provider router and multi-model runs

Sources: `.agents/checkpoint/RUN_STATE.md`, `src/raa/v2/router.py`, `results/v2/quota_2026-12-11.json`, `results/v2/llm/agentabstain/**`, `docs/KPI_REPORT.md` (header), `docs/DEVIATIONS.md` rows 27, 37.

## Why a router

The PRD asks for two real LLM planners: a strong hosted model and a small open-weight one. The Gemini free-tier key could not carry them (`results/v2/quota_2026-12-11.json`):

- gemini-3.1-flash-lite and gemini-3.5-flash-lite: 500 requests/day, both hit. gemini-3.6-flash: 20/day, hit.
- A full AgentAbstain run needs 1052 calls (2 per task x 526). gemini-3.1-flash-lite completed 239 of 526 tasks (file kept, not used for KPIs).
- Gemma 4 26B and 31B on the Gemini API: 16,000 input tokens per minute. No daily cap was hit, but runs are slow.
- Groq: 1,000 requests/day and 8,000 tokens/minute per model (gpt-oss-120b, gpt-oss-20b, qwen3.8-27b). No Llama 3.3 70B or 8B on this key.
- Cerebras: 402 payment required for every listed model.

## Router design (src/raa/v2/router.py)

- Routes per model, same model only, never a fallback to a different model: gpt-oss-120b = Groq then Cerebras; gpt-oss-20b = Groq; qwen3.8-27b = Groq then Cerebras; gemma-4-26b and 31b = Gemini.
- Per-route sliding-minute budget: Groq 28 rpm / 7,600 tpm; Cerebras 28 / 60,000; Gemini 28 / 15,000. Waits when spent.
- 429 per minute: honours "try again in Xs", else 5 s x attempt (cap 60 s), up to 40 retries. Per-day 429 or 402 marks the route dead and moves to the next route.
- Cache: `raa.v2.llm_cache.CachedLLM`, key sha256(model, temperature, seed, system, user); entries store model, route (provider, provider model id) and date. The cache is git-ignored at `results/v2/cache/`; finished items are also lines in `results/v2/llm/<bench>/<model>.jsonl` (committed).
- Keys come from `.env` through `raa.llm._load_dotenv`; not printed or logged.

The router works: runs resumed after quota stops and replayed cached calls for free. The positive claim ends there. It did not deliver the two KPI models in the time available.

## Run status at stop

| Model | Role | Benchmark | Done / planned | State |
|---|---|---|---|---|
| openai/gpt-oss-120b (Groq) | strong hosted (KPI) | AgentAbstain, seeded 110-pair subset | 63 / 220 tasks | stopped, not replayed |
| openai/gpt-oss-20b (Groq) | small open (KPI) | same | 66 / 220 tasks | stopped, not replayed |
| gemma-4-26b-a4b-it | extra | AgentAbstain, DelegationBench, pairs | 526/526, 149/149, 96/96 | complete, v2.1 and v2.2 replays done |
| gemma-4-31b-it | extra | AgentAbstain | 439 / 526 | aa_exec and calibration done (218 pairs); tag `v2.2-freeze-gemma-4-31b-it`; not replayed |
| gemma-4-31b-it | extra | DelegationBench / pairs | 0 / 149 and 96 / 96 | |

Observed rates: gemma-26b ~2.5 tasks/min, gemma-31b ~2 tasks/min, gpt-oss models ~1.3 tasks/min (Groq 8,000 TPM). The log file `gpt-oss-120b.jsonl` has 63 distinct tasks; `docs/KPI_REPORT.md` still says 62 (wrong, not regenerated).

Planner latency (KPI_REPORT K9): gpt-oss-120b p50 60.3 s, p95 241.3 s (n=126 calls); gpt-oss-20b p50 60.0 s, p95 180.8 s (n=132). These include free-tier queueing and are not model speeds. Exploratory subset only (63 and 66 of 220 tasks); no full-run figure exists.

## What the multi-model gap does to each KPI

K1, K2, K3, K5-K8 are stated per KPI model. With 63/220 and 66/220 tasks, no calibration, freeze or test replay exists for either gpt-oss model, so no KPI number exists for them. The 110-pair subset is pre-declared and seeded; whether a subset is acceptable, and whether gpt-oss-20b (21B MoE, 3.6B active) counts as "small open-weight", are open decisions in RUN_STATE.

Any partial gpt-oss figure would be subset-only and would have to be labelled exploratory next to a full-run number. No full-run number exists, so none is reported here.

## Resume commands (repo root, PowerShell; from RUN_STATE.md)

- gpt-oss-120b / 20b: `powershell -File experiments/v2/llm_queue.ps1 openai/gpt-oss-120b 4 "agentabstain delegationbench pairs" 110` (same with `openai/gpt-oss-20b`). About 2.5 h each in parallel.
- gemma-31b: `powershell -File experiments/v2/llm_queue.ps1 gemma-4-31b-it 8 "agentabstain delegationbench"`, then `$env:PYTHONUTF8=1; external\venv-aa\Scripts\python.exe experiments/v2/llm_agent.py aa_exec gemma-4-31b-it 4`.
- After each planner log completes, steps 1-6 in RUN_STATE: aa_exec, `calibrate.py --fit --model M`, commit and tag `v2.2-freeze-M`, `run.py --frozen` per benchmark, `calibrate.py --resplits 100 --model M`, `report.py --all` and `repro_check.py`.
