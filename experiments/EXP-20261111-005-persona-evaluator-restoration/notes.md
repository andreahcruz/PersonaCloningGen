# October persona evaluator restoration — CPU readiness report

Status: **TESTED**, not an independently validated persona metric. No model
quality was measured and no judge was invoked. User approved targeted
methodology restoration; no repository reset/restore/checkout was performed.

Baseline: `95db4f54a518cb273ea9118b10b9175eeb9668be`, 2026-10-30. It is the latest
pre-November Git baseline found, including the functioning October evaluator
and late-October comparison tools. The four core files last changed October 4;
their full per-file commit identities and hashes are in `config/baseline.json`.
All 23 audited files match after Windows line-ending normalization. No core
metric source replacement was necessary: November evaluators were separate
experiment implementations. Exact Git blobs are preserved in `config/october/`.

The active policy is now `october-2026.v1`, exposed by
`host_finetune/persona_evaluator.py` and `.json`. It delegates calculations to
the unchanged October modules. The entry point's only command-line behavior
prints the policy; it does not execute an evaluation. No previous experiment is
automatically migrated to this profile.

Changed/added in this task:

- New `host_finetune/persona_evaluator.py` and `.json`: active metric API,
  policy/archive registry and separately versioned safety boundary.
- New `tests/test_persona_evaluator.py`: synthetic CPU parity and safety tests.
- New `docs/evaluation/ACTIVE_PERSONA_EVALUATOR.md`; pointer in evaluation README.
- New DEC-033 and FT-EVAL-RESTORE-01; synchronized project task/state/handoff.
- This isolated experiment: pinned sources, audit evidence, package snapshot,
  tests, manifest, preservation evidence and check logs.

Unchanged: the four original evaluator modules, October judge/calibration/
format/statistical tools, training and model-loading implementations, canonical
tokenization, cuDNN/checkpoint fixes, resource monitor, datasets/splits/provenance,
model weights and all pre-existing registered experiment artifacts. Existing
dirty worktree changes, including training fixes and the pre-existing Model F
score files, are retained. `metrics/preservation.json` records the read-only
hash comparison; `raw/git_status_before.txt` records the initial dirty state.

Historical selection was checked from saved **summaries**, without rescoring
saved outputs. `raw/historical_selection_evidence.json` preserves the extracted
metadata. EXP-20261004-007 did not use writing as a selector because the judge
had not run. EXP-20261004-008 records calibrated writing/stance and includes
those axes and guarded utility in rankings. EXP-20261005-003 records the final
judged comparison. Training checkpoint selection in EXP-20261003-005 was best
validation loss, not retroactively a persona score. Gold overlap, best-of-20
BERTScore and TF-IDF authorship are not active selectors.

Active metrics: original surface author-style z distance; six 1–5 writing
dimensions including coherence; framing and advice stance; lexical task
adherence; original format, sentence-ending and 12-word copy gates. Utility is
null unless every constituent is selection-calibrated and gates pass. The
October fixed-length voice comparison remains separate (100 words, 150-word
sensitivity, short texts missing), rather than changing the original selector.
Original held-out reference ownership and calibration definitions are retained.

Compatibility limits are explicit. `october-safety.v1` rejects malformed scores
and missing selector cells instead of coercing them to defaults/zero. Its valid
fixture behavior matches October, but invalid-input behavior intentionally
differs. The defensive system/user message envelope preserves rubric text but
is **not judge-calibrated** and cannot promise injection resistance or exact
historical judge outputs. Do not reuse an old calibration result for new
models/tasks or this transport. Family-clustered statistics, manifests and raw
cap/EOS/termination telemetry remain available. Missing scores remain missing.

November EXP010 combined and EXP011 separated v1/v2 contracts, factual-support
classifications, controls, raw generations, scores and reports are externally
designated historical/experimental in the new registry. Nothing was deleted,
moved or relabeled inside frozen artifacts. November factual classes remain
optional explicitly versioned diagnostics and do not become October scores.

Verification: **48 CPU tests passed**, including the actual archived October
test sources and new differential tests. Coverage includes deterministic style
features/reference normalization, rubric text/ranges, stance behavior, full
synthetic rows, format/copy/completion gates, aggregation, missingness,
version identifiers, strict parsing, short-text exclusion and source-family
clustering. A subprocess import check confirms the new entry point imports
neither torch nor transformers. Exact command/output: `raw/cpu_regression.txt`.
Manifest and project-state outputs are recorded separately under `raw/`.

No generations, saved response evaluations, judge calls, GPU model loads,
training, dependency changes, deployment, commit or push were performed.

Remaining risks: the October distance still rewards length; generic controls
are weak tests of distinctive Lemkin voice; stance saturates; task matching is
lexical; sentence-final completion can pass a capped answer; copy indexing has
heuristic limits; and one-judge sanity calibration is not independent human
validation of coherence/persona measurement. The restoration is not evidence
that these metrics measure the full-document objective well. Stop here; any
model evaluation or prospective judge calibration needs a separately authorized
run with its own frozen protocol.

Final checks: manifest check **PASS, zero errors/warnings**; project-state check
**PASS, zero errors, two pre-existing unregistered Model F warnings**. All 4,906
snapshotted protected files match their pre-edit SHA-256 values. This includes
all pre-existing registered EXP files and existing training Python sources;
it is not an assertion that every external model-cache byte was rehashed.
No model/cache/adapter path was written by this task.
