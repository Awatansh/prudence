# qwen/qwen3.8-27b, PRUDENCE v3 final method: sample, not full benchmark
Files: metrics.json (all numbers), runs/ (DelegationBench rows), plan.log/plan.err, v3/ (empty: audit never completed).
Planner logs: results/v2/llm/{agentabstain,aa_exec,delegationbench}/qwen/qwen3.8-27b.jsonl (uncommitted).
Completed: DelegationBench 50/50 rows; AgentAbstain 86/120 tasks logged = 42/60 declared pairs complete (qwen Groq daily cap, 429).
Audit (gpt-oss-20b, 120b) and sufficiency question: not run (Groq daily caps); features = NAMES22 only. Cerebras was not used (the router tried it once as a fallback, 402).
No self-consistency samples (frozen.yaml sets inconsistency = 0). Script: experiments/v2/v3_bench_qwen.py. Not committed.
