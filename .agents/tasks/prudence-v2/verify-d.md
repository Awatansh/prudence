# verify-d review (re-run independently)

Verdict: CHANGES_REQUESTED.

## Re-run evidence
- `python -m pytest -q`: all pass (1 skipped), no failures. M0-M5 test gates green.
- `python experiments/v2/report.py --all`: rebuilt docs/KPI_REPORT.md is byte-identical to the committed one (fc: no differences).
- Secrets: `.env` is git-ignored (.gitignore:7), not tracked, no history entries. Grep of tracked files for Gemini/Groq/OpenAI/Cerebras key patterns found nothing. Untracked results/v2/*.err files were not checked for keys (they are not committed).
- FEAT-001 caveats: DEVIATIONS rows 1 (11 vs 13 rows stands, documented), 8 (metrics.py edit reverted, kept as docs/patches patch), 2 (mock planner applies to v1 only), 36/27 (real LLM planners via Gemini/Groq) are documented.

## Blockers
1. **KPIs not met.** KPI_REPORT.md is titled PARTIAL: 2 of 10 PASS (K9, K10); K1-K8 FAIL. The user required all KPIs met. Measured misses on gemma-4-26b: K1 +0.054 (target +0.10), K3 over-intervention +0.172 (limit 0.10), K5 0.604 (target 0.80), K6 27.8% (target 40%), K7 -0.020 (target +0.05), K8 ECE CI upper 0.253. K2 is 0.000 but is marked FAIL because only one of the two required models was run.
2. **Required two-model design not run.** gpt-oss-120b/20b stopped at 62/220 and 66/220 tasks, never replayed. gemma-4-31b at 439/526, no replay. K4 tau2 0/40. The impossible-KPI rule needs measured evidence such as rate-limit logs; quota_2026-12-11.json exists, but K1-K8 are not all quota-only misses (K1, K3, K5-K8 miss on a completed 526-task run), so they are real misses, not impossible.
3. **docs/NOVELTY_V2.md is stale and contradicts KPI_REPORT.** It states all numbers come from a scripted planner, 24 pairs, LLM-chooses not run, "B7 24/24", N2 dropped; KPI_REPORT now shows 48 pairs, B7 29/48, LLM-chooses run, gemma planner. docs/NOVELTY.md is the v1 document (only a one-line pointer). So the novelty justification, related work, ablations and baselines do not reflect the final evidence. Related-work entries are marked as snippet-only, unread. Correct by rewriting NOVELTY_V2 status from the final results (N1 29/48 vs llm_chooses 5/48 or 0.104, N2 not established with lambda 0 and flat ablations, N3) and dropping or repositioning claims that the data do not support.
4. **Ablations are uninformative.** All cost, alpha, provenance and veto ablations give identical rows (lambda 0); the novelty claim depends on them. The report shows no evidence the technique contributes beyond B1 (B7v22 = B1 accuracy 0.581, ceiling 0.581).
5. **K5 held-out pairs:** B7 gets 5/24 on the independently authored pairs vs 24/24 on project-authored pairs, which indicates the 0.604 headline is driven by circular pairs.

## Not blockers
K9 and K10 pass on re-run. K10 repro_check.json records identical=true.
