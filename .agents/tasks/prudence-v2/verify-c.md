# Verify group C (K8-K10)
Re-ran at HEAD 072ee92.

| KPI | Command | Measured | Verdict |
|---|---|---|---|
| K8 | `python experiments/v2/report.py --kpi K8` | Only gemma-4-26b-a4b-it has logged calls: ECE 0.089, bootstrap CI [0.029, 0.253], 36 test write calls. Neither KPI model (openai/gpt-oss-120b, gpt-oss-20b) has calibration data. `combine()` (report.py:136-141) needs every KPI model, so the report prints FAIL (numeric target met: no, real-LLM requirement met: no). | FAIL |
| K9 | `python experiments/v2/bench_gate.py` | n=4800, p95 0.0185 ms (limit 20), p50 0.016 ms. llm_calls_in_gate 0, network_connects_in_gate 0. Logistic gate p95 0.209 ms (n=725). pass=true. LOOKUP and planner latencies are reported separately in KPI_REPORT. | PASS |
| K10 | `python experiments/v2/repro_check.py` (clones HEAD, no external/ or cache, runs `report.py --all`, diffs docs/KPI_REPORT.md) | identical=true, report_exit 0. The byte counts differ (16511 vs 16321) only because of CRLF normalisation. | PASS |

## Blocker
K8: the 0.089 ECE comes from a non-KPI Gemma model. It rests on 36 calls and its CI upper bound is 0.253. The two required KPI models have no logged calls, so K8 is not met. Per the PRD's impossible-KPI rule the report must stay FAIL unless the KPI-model runs are produced or the shortfall is documented with measurements. Reliability plot results/v2/plots/reliability.png exists, but it does not cover the KPI models.

K8 has not passed, so the group is not approved.
