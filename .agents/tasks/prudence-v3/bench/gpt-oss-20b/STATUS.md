# gpt-oss-20b sampled run: stopped at the Groq daily cap (sample, not full benchmark)

Status: incomplete. No metrics computed.

- Groq returned a per-day 429 ("Rate limit reached for model openai/gpt-oss-20b", classified by the router as a daily cap) and the router stopped. Per the orchestrator instruction, the run was stopped and the partial log kept.
- AgentAbstain planner (60 declared pairs, 120 tasks): 16 pairs complete (both tasks), 1 pair half done, 43 pairs not started. Log: `results/v2/llm/agentabstain/openai/gpt-oss-20b.jsonl` (77 rows in total; earlier rows come from pairs outside the sample).
- DelegationBench (50 declared rows): 12 done, 38 not started. Log: `results/v2/llm/delegationbench/openai/gpt-oss-20b.jsonl`.
- Not run: aa_exec replay, audit and evidence-sufficiency calls (these use the same model and the same daily cap), and the eval.
- Resume after the daily reset, using the same sample and cache. The cached rows are not re-requested.
  ```
  $env:V3_SUBSET = ".agents\tasks\prudence-v3\subsets.json"
  external\venv-aa\Scripts\python.exe experiments\v2\llm_agent.py agentabstain openai/gpt-oss-20b 3
  external\venv-aa\Scripts\python.exe experiments\v2\llm_agent.py delegationbench openai/gpt-oss-20b 3
  external\venv-aa\Scripts\python.exe experiments\v2\llm_agent.py aa_exec openai/gpt-oss-20b 3
  external\venv-aa\Scripts\python.exe experiments\v2\v3_bench_sample.py audit openai/gpt-oss-20b
  external\venv-aa\Scripts\python.exe experiments\v2\v3_bench_sample.py eval openai/gpt-oss-20b   # -> results.json here
  ```
- Known bug, left unfixed: `llm_agent.py` writes `quota_stop_<model>.json`, and a model id that contains `/` makes that write fail with FileNotFoundError. The thread raises, but the router has already stopped the run.
