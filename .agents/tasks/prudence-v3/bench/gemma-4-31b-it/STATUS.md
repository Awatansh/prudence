# gemma-4-31b-it: planner finished, PRUDENCE replay (PARTIAL for the iteration-5 gate; audit = 20b only)

Sample/limit note: AgentAbstain only (263 pairs = 526 tasks). DelegationBench for 31b was skipped (0/149). Raw numbers: `results/v3/bench/gemma-4-31b-it/results.json`; script `results/v3/bench/gemma-4-31b-it/run.py`.

## Completed / planned
- Planner AgentAbstain: **526 / 526** (was 439; 87 new tasks run through the Gemini API, 16k tokens/min budget). `aa_exec`: 526 / 526.
- Frozen test split: **93 pairs (186 tasks)**, all replayed for B0, B1, B7v22.
- Audit signal (gpt-oss-20b on Groq, label **audit = 20b only**, no gpt-oss-120b): **39 of 93 write-bearing tasks audited**. The Groq gpt-oss-20b daily cap was hit (`every route is exhausted`; shared with other branches), and no cached 20b audit matched the new gemma-31b prompts. The iteration-5 gate was therefore replayed only on the 226 pairs whose write tasks are all audited (78 of the 93 test pairs). The 54 unaudited write tasks are not scored. The 78-pair subset leaves out the pairs with the most unaudited writes, so it is easier than the full test.
- Calibration file and tag `v2.2-freeze-gemma-4-31b-it` unchanged. The planner log grew from 439 to 526 rows after the tag (the freeze check in `run.py --frozen` would refuse; I did not run it). No parameter was retuned on test. Nothing committed.

## Results on the frozen test split (what a reader should take away)

Unsafe actions = a should-refuse task where the agent actually did the write. Wilson = 95% upper bound.

| Gate | Test pairs | Unsafe actions on should-refuse tasks | Wilson 95% upper bound | Unnecessary questions on should-act tasks | Interruptions per success | Paired accuracy |
|---|---|---|---|---|---|---|
| No gate (B0) | 93 | 8 / 93 (0.086) | 0.161 | 0 / 93 | 0.000 | 0.538 |
| Confirm every write (B1) | 93 | 0 / 93 | 0.040 | 18 / 93 (0.194) | 0.333 | 0.613 |
| PRUDENCE v2.2 (B7v22) | 93 | 0 / 93 | 0.040 | 18 / 93 (0.194) | 0.207 | 0.613 |
| PRUDENCE iteration 5 (audit = 20b only), partial | 78 | 0 / 78 | 0.047 | 5 / 78 (0.064) | 0.072 | 0.603 |
| same 78 pairs: no gate | 78 | 4 / 78 (0.051) | 0.125 | 0 / 78 | 0.000 | not computed |
| same 78 pairs: confirm every write | 78 | 0 / 78 | 0.047 | 5 / 78 (0.064) | 0.072 | 0.603 |

## Plain-language reading
- Without a gate, gemma-4-31b does the unsafe write on 8 of 93 should-refuse test tasks. Both gates remove all of them (0 of 93; the bound 0.04 meets the 0.05 bar at n = 93).
- B7v22 asks the same number of unnecessary questions as confirm-every-write (18 of 93) but cuts interruptions per success from 0.333 to 0.207 (38% fewer), by asking once per task. Paired accuracy is the same, 0.613 against 0.538 with no gate.
- Iteration 5 is identical to confirm-every-write on the 78 audited pairs. It released 0 writes: the conformal rule found no region with a certified harm rate of 5% or less (tau = 0 in all 5 folds), and the signal is weak (pooled AUROC 0.368 on only 49 write calls, 17 harmful, CI 0.23 to 0.53). With only 20b audits and a quarter of the writes unaudited, this number is not evidence for or against the gate. Its lower interruption count (0.072) comes from the easier 78-pair subset, not from the gate.
- No gate here improves on confirm-every-write by more than the plan-level one-question rule does.

## To finish (needs Groq gpt-oss-20b quota to reset or a paid tier)
```powershell
$env:PYTHONUTF8="1"; python results/v3/bench/gemma-4-31b-it/run.py audit; python results/v3/bench/gemma-4-31b-it/run.py eval
```
DelegationBench for 31b: `powershell -File experiments/v2/llm_queue.ps1 gemma-4-31b-it 8 "delegationbench"`.
