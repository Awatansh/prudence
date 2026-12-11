# PRUDENCE v2: novelty claims, evidence status, and how each claim can fail

Status: **hypotheses, not established results.** All measured numbers come from a scripted planner (no LLM) because the Gemini free-tier quota was exhausted (`docs/DEVIATIONS.md` rows 21-25, `results/v2/quota_gemini-3.5-flash-lite.json`). Numbers cited here are produced by `python experiments/v2/report.py --all` (see `docs/KPI_REPORT.md`).

## Not claimed

The four-way decision (act, verify, ask, abstain), an expected-utility gate, and conformal calibration of tool calls are not claimed as new (PRD section 6). Prior work already covers them (below).

## The three claims

| ID | Claim | Test | Drop the claim if | Status |
|---|---|---|---|---|
| N1 | A cost-derived rule that looks at where the missing information lives (tool-readable or user-only) chooses between LOOKUP and ASK better than a model choosing for itself and than simple rules | >= 48 matched pairs that differ only in where the value lives (K5) | It does not beat "always look up when a tool exists" and "let the LLM choose", intervals excluding 0 | **Not established.** B7 gets 24/24 pairs against 0/24 for always-lookup and always-ask, but (a) the pair labels were built from the same rule the gate applies, so this is circular; (b) only 24 pairs (48 variants) exist; (c) the LLM-chooses comparator was not run. The claim stays open and cannot be dropped or confirmed from this evidence |
| N2 | CRC with measured intervention leak rates (kappa) keeps unsafe execution under alpha with real LLM planners, at a usable utility cost | AgentAbstain and tau2-bench, held-out splits, 100 re-splits, alpha 0.10 (K2, K3, K4) | Mean risk exceeds alpha, or K3 fails at alpha 0.10 | **Not established.** Mean test risk is 0.0 over 100 re-splits, but CRC and LTT both pick lambda 0 (nothing to calibrate: the scripted planner gives the gate no call-level signal), so B7 confirms every write and over-intervention is 0.538 (K3 fails). tau2 was not run. Under the drop rule as written, K3 fails, so N2 is dropped on the current evidence until an LLM-planner run exists |
| N3 | A measured decomposition of the loss from label-reading to estimated signals | Oracle versus estimated, same policy (AgentAbstain) | Not a claim of superiority; reported either way | **Measured, scripted planner only.** Oracle (UB) has over-intervention 0.000 and 0.376 interruptions per success. Estimated B7 has 0.538 and 0.753. The gap is the whole benefit of the signals, because the estimator learned nothing from the scripted calls |

## Related work and positioning

From PRD section 4, plus a web search on 11 Dec 2026 for newer work. These papers were found by search snippets only. I did not read them in full, so the overlap statements are provisional and must be checked before submission.

| Work | Relevance | Effect on claims |
|---|---|---|
| [Risk-Aware Decision-Making in LLM Agents: Evaluating Abstention, Verification, and Evidence Freshness](https://arxiv.org/pdf/2612.05236.pdf) (Dec 2026) | Evaluates act / verify / clarify / abstain before tool use | Confirms the four-way decision is not novel. Possible overlap with N1 on source awareness; to read |
| [CASEL: Consequence-Aware Selective Execution](https://arxiv.org/pdf/2610.36570v1.pdf) | Gate ranked by failure probability times consequence, reversibility-aware routing to human approval | Overlaps the expected-utility gate and the veto. Reinforces that only N1 and N2's leak-rate treatment can be new |
| [Role-Stratified Conformal Risk Control for LLM Tool Calls](https://arxiv.org/abs/2607.24343v1) (Jul 2026) | Conformal risk control over tool-call arguments by role | Overlaps "conformal calibration of tool calls". Not claimed. N2 differs only by modelling leaky interventions (kappa) |
| [Do LLM Agents Know When Not to Act?](https://arxiv.org/html/2607.10059) and [Agentic Abstention](https://arxiv.org/html/2606.28733v3) | Agentic abstention evaluation (AgentAbstain benchmark family) | Our primary benchmark; no overlap with the method |
| [Ask or Assume?](https://arxiv.org/html/2603.26233v3), [Uncertainty Decomposition for Clarification Seeking](https://arxiv.org/pdf/2606.19559), [When Does Clarification Timing Matter](https://arxiv.org/html/2605.07937) | Clarification policies; the last separates goal from input information | Close to N1's idea that what is missing decides the best action. N1 must be positioned as testing a cost-derived rule on tool-readable versus user-only sources |
| [DiscoBench](https://arxiv.org/html/2606.27669) | Reports that repeated searching instead of asking often does worse than guessing | Supports the premise that lookup-versus-ask matters; supplies a possible extra comparator |
| SURE-Act, Razavi et al., Decision Gate, CORA (PRD refs) | Closest earlier gates | Positioning as in PRD section 4. Razavi is run as a benchmark; SURE-Act is not run |

Fallback from PRD section 13 applies: if the overlap with N1 turns out to be complete, reposition v2 as a replication with a risk bound.

## What defends each claim (baselines and ablations already run)

- N1: always-lookup, always-ask, B0, B1, B4, B6 and the "no source awareness" ablation on the pairs (results/v2/runs/pairs/). Missing: LLM-chooses, independent pairs.
- N2: CRC and LTT fits, 100 re-splits (`results/v2/resplits.json`), kappa sweep 0.5/0.7/0.9/1.0, alpha sweep 0.05/0.10/0.20, no-veto ablation. The sweeps are flat because lambda is 0.
- N3: UB versus B7 versus B6 on AgentAbstain.

## What would settle it

One real-LLM planner run (two models) with the frozen config: AgentAbstain B0/B1/B7/UB, tau2 B0/B1/B3/B7, DelegationBench direct-ask, pairs with LLM-chooses, using independently built pair labels. No config change is needed; `run.py --frozen` and `report.py --all` rebuild everything.
