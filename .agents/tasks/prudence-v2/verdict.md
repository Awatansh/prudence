# Prudence v2 merged review

Verdict: CHANGES_REQUESTED. All four verifiers (a, b, c, d) report approved=false. All four files were present.

## Per-KPI status
| KPI | Status | Evidence |
|---|---|---|
| K1 | FAIL | +0.054 vs >= +0.10, one model only |
| K2 | Not met | 0/93 on one model; two-model requirement unmet |
| K3 | FAIL | over-intervention +0.172 vs cap 0.10 |
| K4 | FAIL | tau2 not run (0/40) |
| K5 | FAIL | 0.604 vs 0.80; 5/24 on independent pairs |
| K6 | FAIL | 27.8% vs 40% |
| K7 | FAIL | -0.020 vs +0.05 |
| K8 | FAIL | ECE only for non-KPI model |
| K9, K10 | Unconfirmed | no verifier reported evidence |

## Findings
See verdict.json for the full deduplicated list. Main blockers:
- gpt-oss-120b/20b runs incomplete (62/220, 66/220) and never replayed.
- Ablations are identical because lambda=0, and B7v22 matches B1 accuracy (0.581), so novelty is not shown.
- docs/NOVELTY_V2.md is stale and contradicts KPI_REPORT.
