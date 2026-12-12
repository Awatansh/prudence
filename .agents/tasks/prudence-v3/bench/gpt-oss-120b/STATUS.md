# gpt-oss-120b sampled run: not run, needs paid Groq tier (sample, not full benchmark)

**For the report's external-requirements section:** the gpt-oss-120b planner run needs a paid Groq tier. The free tier allows 200,000 tokens per day for this model; the declared sample needs about 0.7-0.8M tokens.

- Decision (orchestrator, option a): branch stopped and reported as an external requirement. No gpt-oss-120b metrics exist. No more gpt-oss-120b tokens are spent by this branch.
- What ran: the planner on the declared sample (60 AgentAbstain pairs = 120 tasks, then 50 DelegationBench rows), through `experiments/v2/llm_agent.py` with `V3_SUBSET=.agents/tasks/prudence-v3/subsets.json`, router + request-hash cache, Groq only (no Cerebras).
- It stopped after 19 of 120 AgentAbstain tasks. Groq's reply: `tokens per day (TPD): Limit 200000, Used 198793`. Every branch that calls gpt-oss-120b shares this cap. Request quota was not the limit (891 of 1,000 left).
- Kept: the 19-task partial log `llm/agentabstain/openai/gpt-oss-120b.jsonl` and the cached responses in `results/v2/cache/`. A resume skips finished rows and cache hits.

## Resume command (with a paid key or after quota resets; from the repo root)

```powershell
$env:PYTHONUTF8="1"; $env:V3_SUBSET=".agents\tasks\prudence-v3\subsets.json"
foreach ($b in "agentabstain","aa_exec","delegationbench") { & external\venv-aa\Scripts\python.exe experiments/v2/llm_agent.py $b openai/gpt-oss-120b 3 }
```

Note: `llm_agent.py` writes to `results/v2/llm/` by default. The partial log here came from a wrapper that set `OUT` to this folder. To resume this log, copy it to `results/v2/llm/agentabstain/openai/gpt-oss-120b.jsonl` first, or set `OUT` the same way.
