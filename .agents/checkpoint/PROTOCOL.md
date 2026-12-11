# PRUDENCE checkpoint protocol (the whole project state lives in two files)

Files (repo root `docs/checkpoint/`):
- `POSITIVES.md`: everything that works and is novel/pitchable. Target ~1000 lines. Sections: pitch, novelty claims (N1-N3) with exact evidence, every measured win (even small), engineering improvements since v1, reproducibility/trust features, related-work positioning, jury Q&A, per-KPI "what held up".
- `NEGATIVES.md`: everything that failed, missed or is weak. Target ~1000 lines. Sections: per-KPI misses with numbers and CIs, root cause, what was tried, open risks (small n, circular labels, quota, scripted-planner caveats), threats to validity, overlap with prior work, concrete fix list ranked by expected gain, status (OPEN/IN-PROGRESS/FIXED) per item with date.
- Optional per-topic detail reports in `docs/checkpoint/detail/` (one per KPI, novelty, data/adapters, router/LLM, tau2).

Rules for every number: it must come from `results/` via `python experiments/v2/report.py --all` or a cited file path. No invented, rounded-up, or subset-only figures unless labelled "exploratory subset" next to the full number. Negatives are never deleted; fixed items stay with the fix commit hash and new measured value.

## Run loop (one run = one session)
1. LOAD: read POSITIVES.md, NEGATIVES.md, docs/KPI_REPORT.md, git log -10. Do not re-read the whole repo.
2. PICK: take the top OPEN items from NEGATIVES.md (max 3 per run).
3. WORK: fix them (method changes only on train/calibration splits; test replay once after a new freeze tag). Run tests.
4. SAVE: update NEGATIVES.md (status, new numbers), POSITIVES.md (new wins), docs/KPI_REPORT.md, commit with message `checkpoint: <date> <items>`, write `.agents/checkpoint/LAST_RUN.md` (what was done, what is next, commands, blockers).
5. TERMINATE and ASK: the final step stops all work, sends a send_message severity=warning to the parent with the LAST_RUN.md summary and asks in the terminal: "Run again? (yes/no)". No GUI pop-up. It must wait for the typed answer. Yes = start a new run at step 1. No = end.

Safety: never print/commit .env keys; no force-push; no test-set tuning.

