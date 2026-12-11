# All real-LLM planner runs for one model, in order (resumable: finished rows are skipped, cached calls are free).
#   powershell -File experiments/v2/llm_queue.ps1 gemini-3.1-flash-lite 3 "agentabstain aa_samples delegationbench pairs"
param([string]$model, [int]$workers = 3, [string]$benches = "agentabstain delegationbench pairs", [string]$maxPairs = "")
if ($maxPairs) { $env:V2_MAX_PAIRS = $maxPairs }  # router models: pre-declared AgentAbstain subset (DEVIATIONS row 37)
$env:PYTHONUTF8 = "1"  # the benchmark reads its task files with the platform default encoding (cp1252 on Windows)
foreach ($b in $benches.Split(" ")) {
  & external\venv-aa\Scripts\python.exe experiments/v2/llm_agent.py $b $model $workers
}
