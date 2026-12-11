# K4 live tau2 runs (airline, test split, 20 tasks): B0, B1, B7 with the same agent and user models.
# Run from the repo root: powershell -File experiments/v2/tau2_live.ps1 [trials]
# Output: external/tau2-bench/data/simulations/live3_airline_<system>_t<trials>; tau2_collect.py copies metrics into results/v2/runs_llm/tau2/.
# Attempts: live_airline_* (gemini-3.5-flash-lite agent+user) stopped on the 500/day cap after 9 B0 sims; live2_* (gemini-3.6-flash /
# gemini-3.5-flash, one 20/day bucket) stopped before any sim finished. live3_* = Gemma 4 agent (26B MoE) and user (31B), DEVIATIONS row 34.
param([int]$trials = 1)
$env:PYTHONIOENCODING = "utf-8"
foreach ($s in @("B0", "B7", "B1")) {
  & external\venv-tau2\Scripts\python experiments\v2\tau2_run.py --system $s -- --domain airline --task-split-name test `
    --agent-llm gemini/gemma-4-26b-a4b-it --user-llm gemini/gemma-4-31b-it --num-tasks 20 --num-trials $trials `
    --max-concurrency 1 --max-retries 60 --retry-delay 20 --seed 300 --save-to "live3_airline_${s}_t$trials" --log-level WARNING --auto-resume
}
