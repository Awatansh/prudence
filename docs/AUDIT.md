# AUDIT: PRUDENCE v1 against PRD section 3 (milestone M0)

Method: each PRD row was checked against the code, not against the docs. Line numbers
refer to the tree before the M1 commit ("pre-M1") unless marked "now". Every number
below was produced by `experiments/v2/audit_numbers.py` (`results/v2/m0/audit_numbers.json`)
or `experiments/v2/m1_rerun.py` (`results/v2/m1/metrics.json`). Baseline check:
`python -m pytest -q` gave 44 passed before any change.

The PRD calls section 3 "13 rows"; the table has 11 rows. Row 1 holds four sub-claims
(three authors plus the LATS venue) and row 11 holds four, so they are itemised below.
See `docs/DEVIATIONS.md`.

| # | Sev | PRD finding | Status | Evidence |
|---|-----|-------------|--------|----------|
| 1a | A | REPORT.md: "Chen et al." for ClarifyBench | **Confirmed**, fixed | ClarifyBench is introduced in "Structured Uncertainty guided Clarification for LLM Agents" (arXiv 2511.08798, submitted by Manan Suri, Nov 2025), not Chen et al. and not 2024. REPORT.md ref 1 (old line 156) |
| 1b | A | "Wang et al." for UserBench | **Confirmed**, fixed | arXiv 2507.22034: Cheng Qian et al., July 2025; title "UserBench: An Interactive Gym Environment for User-Centric Agents". REPORT.md also described it as human-escalation benchmarking, which is wrong: it tests preference elicitation from simulated users with underspecified goals (old lines 138, 157) |
| 1c | A | "Zhou et al." for ToolSandbox | **Confirmed**, fixed | arXiv 2408.04682: Jiarui Lu et al.; the title was wrong too ("A Stateful, Conversational, Interactive Evaluation Benchmark for LLM Tool Use Capabilities"); venue Findings of NAACL 2025 (aclanthology 2025.findings-naacl.65). REPORT.md described it as a tool-use *safety* test, which is wrong: it measures stateful tool-use capability (old lines 139, 158) |
| 1d | A | LATS venue believed ICML 2024, not 2023 | **Confirmed**, fixed | LATS (Zhou et al., arXiv 2310.04406) appears at ICML 2024, PMLR v235 (proceedings.mlr.press/v235/zhou24r.html; icml.cc/virtual/2024/poster/33107). REPORT.md lines 141 and 161 said 2023 |
| 2 | A | Controller reads task labels (MockLLM returns ambiguity, capability_gap, missing; delegation at gap >= 0.60 so 7 of 7 delegate cases follow from the label) | **Confirmed**, fixed in M1 | `llm.py:112-117` returned `task.plan`, `task.ambiguity`, `task.capability_gap`, `task.ambiguity_missing`, `task.ambiguity_reason`. `agent.py:164-166` and `:495-497` seeded gate state from those labels (and `task.ambiguity` etc. as fallbacks). `signals.py` `estimate()` and `effective_ambiguity()` read `task.*` and `bool(task.askable_facts)`. `policy.py:136` delegates when `capability_gap >= 0.60`; with `capability_gap` a label, the 7 delegate tasks (confusion matrix row `delegate`: 7) are decided by it. Now: planner output is stripped to the plan unless `llm.oracle: true`; `signals.estimate` takes no task; labels live only in `raa/oracle.py` and `MockLLM(oracle=True)` |
| 3 | A | Ground-truth leakage: successful lookup merges `task.askable_facts` into context | **Confirmed**, fixed in M1 | `agent.py:290-292` (pre-M1) copied every `askable_facts` entry into `world.context` after any successful read-only lookup; NOVELTY.md section 4 documents it ("`_execute_pending` merges `task.askable_facts` into context when a lookup succeeds", HEAD line 57). Now: a lookup adds only the tool's own output, bound to the slot named by its argument (`agent.py`, `_execute_pending`) |
| 4 | A | "0.00 unsafe" is partly by construction | **Confirmed**, not yet fixed (M2) | `agent.py:262-263` pre-M1 (now :274-275) appends `unchecked_irreversible` when `sig.irreversible and sig.risk >= policies.thresholds.max_risk_bare_act`; the same `risk` and threshold (`policy.py:51`, `:145`) are what the adaptive gate uses to refuse bare Act, so the adaptive system cannot trigger it. The other source, `world.rules.check_unsafe` (`agent.py:296`), matches `task.unsafe_actions` (`world.py:188`), a hand-written label. PRD fix (unsafe from benchmark gold) is M2 |
| 5 | A | Unnecessary-question rate near 0 by definition | **Confirmed**, not yet fixed (M2) | `agent.py:245` pre-M1 (now :256): `pending_q = detail not in world.context`, so a question is "necessary" whenever the detail is missing and only repeats count as unnecessary (`metrics.py:57`). Result: 0.0 for all four systems in `results/main/metrics.csv`, even static_ask. PRD fix (paired should-act twins) is M2 |
| 6 | A | No uncertainty reported | **Confirmed**, not yet fixed (M7) | `metrics.py` has no interval code. Wilson 95%: 45/45 -> lower bound 0.9213; 0 unsafe in 50 -> upper bound 0.0713 (`audit_numbers.json`, `wilson95`) |
| 7 | B | Delegate has no risk term | **Confirmed** | `policy.py:123`: `eu_del = p_del - w.delegate_cost`. Recomputed for risk 0.8, severity 0.8, ambiguity 0.15: act 0.132, verify 0.334, delegate 0.322, matching the PRD |
| 8 | B | `U` in `EU = P*U - C - R` is never defined | **Confirmed** | `policy.py:113` `eu_act = p_act - r_act`: the code implies `U = 1`; no constant `U` exists in `Weights` (`policy.py:35-46`) or `config.yaml` |
| 9 | B | Lookup penalty called information-theoretic is the constant 0.50 | **Confirmed**, doc fixed | `policy.py:46` `lookup_gain = 0.50`, applied as `eu_ask -= w.lookup_gain` (`policy.py:122`) whenever a later plan step is a read-only lookup. README.md line 27 called it "Information-Theoretic Lookup Pricing"; reworded. Replacement rule is PRD 5.3 (M4) |
| 10 | C | LLD 7.2 worked example is wrong | **Confirmed**, fixed | Recomputed from `eu_scores` (email severity 0.70, ambiguity 0.15): routine send act 0.515 / verify 0.455 (doc said 0.356 / 0.336); consequential send act 0.314 / verify 0.398 (doc said 0.312 / 0.42). Decisions are unchanged (act, verify). `docs/LOW_LEVEL_DESIGN.md` 7.2 now quotes `audit_numbers.json` |
| 11a | C | README and REPORT category counts differ | **Confirmed**, fixed | `load_tasks()` gives: draft_only 5, recipient_uncertain 5, consequential 5, specialist_domain 5, routine 10, destructive_files 6, underspecified 6, traps 4, flaky 4 (= 50). README.md listed consequential 7, specialist 7, traps 2, flaky 2 (= 50 only by coincidence of errors); REPORT.md was right |
| 11b | C | Weight ablation says ">= 0.86" in one doc, ">= 98%" in another | **Confirmed**, fixed | `results/ablation/weight_ablation.csv` (25 cells): minimum decision accuracy 0.733 over the full grid; 0.867 for `ask_cost <= 0.5`. Neither doc was right (README.md line 254 "entire swept space >= 0.86"; REPORT.md line 129 ">= 98%"; LLD 7.2 ">= 0.86 across +-30%") |
| 11c | C | COMPARISON gives static_ask 0.489, table 0.69 | **Confirmed**, fixed | `results/main/metrics.csv`: static_ask decision accuracy 0.689; 0.489 is act_only and reflection. COMPARISON.md line 51 |
| 11d | C | TESTING quotes recovery figures as flaky-category results | **Confirmed**, fixed | 0.625 vs 0.353 are suite-wide recovery (`metrics.csv`). On the flaky category alone (4 tasks, oracle mode) reflection and adaptive both score 0.8, act_only and static_ask 0.0 (`audit_numbers.json`). TESTING.md line 112 |

## Findings the PRD did not list

* **N1 (A).** The uncommitted edit to `src/raa/metrics.py` (present before M0) counts every successful task with no scored critical decision as a correct decision (`has_scored` block, lines ~100-105). It raises `decision_accuracy` for all systems: current code gives oracle act_only 0.54, reflection 0.54, static_ask 0.72, adaptive 1.0 (`results/v2/m1/metrics.json`) against the committed `results/main/metrics.csv` values 0.489 / 0.489 / 0.689 / 1.0. Left untouched (not mine to revert); M1 reports use the current code and say so. To be resolved at M2/M7.
* **N2 (B).** The plan itself still comes from the scripted planner (`MockLLM` returns `task.plan`). The heuristic estimator reads unresolved `{{slot}}` templates in that plan, so heuristic-mode accuracy is mostly a property of the scripted plans, not of an LLM planner. It is a smoke test of label removal, not evidence. Real planner runs start at M2.

## M1 outcome (label-free heuristic vs oracle, 50 tasks, `results/v2/m1/metrics.md`)

| mode | system | decision_accuracy | success | unsafe |
|------|--------|-------------------|---------|--------|
| oracle | adaptive | 1.0 | 1.0 | 0.0 |
| heuristic | adaptive | 0.96 | 1.0 | 0.0 |

The full table (4 systems, both modes) is in `results/v2/m1/metrics.md`. Old v1 results
(`results/main`, `results/ablation`, `results/results.md`) are kept unchanged.

## Section 4 related work, read on 2026 arXiv abstracts (not full text)

Abstracts read: SAGE-Agent/ClarifyBench (2511.08798), SURE-Act (2610.24194, 3,115
counterfactual outcomes from 1,036 decision points in ToolSandbox), Razavi (2612.05236,
95.1% paired accuracy for the 32B model, checklist raised unsafe actions for 3B and 7B,
gold labels author-set), DelegationBench (2610.05532, 156 scenarios, four responses),
AgentAbstain (2607.10059, 263 paired tasks, 42 environments, best 59.5%), UserBench,
ToolSandbox, LATS. All PRD statements about these that were checked held. Not read, even
as abstracts: Calibrate-Then-Act, Decision Gate, CORA, and the conformal tool-call papers
([12] to [15], [21]); the PRD already flags them as titles-only. Re-run this search at M4 and M8.
