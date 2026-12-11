# DEVIATIONS from PRUDENCE_v2_PRD.pdf

| # | PRD says | What was done | Why | KPI affected |
|---|----------|---------------|-----|--------------|
| 1 | Section 3 has "13 rows" | The table has 11 rows; `docs/AUDIT.md` itemises row 1 (4 sub-claims) and row 11 (4 sub-claims) | Count mismatch in the PRD | no |
| 2 | M1: "make the planner adapter strip task labels" | `MockLLM` keeps returning the scripted `task.plan` (the planner's output); it returns ambiguity, capability_gap and missing only when `llm.oracle: true`. The default gate reads unresolved `{{slot}}` templates in that plan | The mock planner stands in for an LLM planner; the plan is its output, not a label. Real LLM planners arrive in M2 | no |
| 3 | M1: "delete the askable_facts merge" | Deleted. A successful read-only lookup now binds its own output to the unresolved slot whose name equals the lookup argument | Task `email_unknown_recipient_04` (lookup then send) needs the tool output to reach the plan. Name-match binding is a shortcut until the M3 dependency graph | no |
| 4 | M1: "re-run v1 with a simple heuristic estimator" | `raa/v2/heuristic.py`: ambiguity 0.85 if a plan slot is unresolved else 0.20; capability gap 0.80 if the plan calls `specialist.resolve`. Constants are declared, not fitted | Matches the v1 mock defaults; structural, not learned | no |
| 5 | v1 stays runnable | v1 tests (`tests/test_all.py`) and `experiments/run_all.py` run in oracle mode (`llm.oracle: true`) so v1 numbers stay reproducible | Default mode is now label-free | no |
| 6 | Rule 3: "never read ... askable_facts ... in controller code" | The simulated user (`world.py`) still reads `task.askable_facts` to answer questions | It models the user, not the controller. The invariance test mutates every other label and scans controller code for label names | no |
| 7 | Row "Delegate has no risk term", "0.00 unsafe by construction", unnecessary-question definition | Confirmed in `docs/AUDIT.md`, not fixed in M0/M1 | PRD assigns them to M2/M4/M7 | no |
| 8 | n/a | Pre-existing uncommitted edit in `src/raa/metrics.py` counts successful tasks without a scored decision as correct | Found during audit; left as is and reported (AUDIT N1) | decision accuracy of v1 |
