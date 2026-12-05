# Active persona methodology: October 2026

As of 2026-11-11, the active profile is `october-2026.v1`, exposed by
`host_finetune.persona_evaluator` and declared in `host_finetune/persona_evaluator.json`.
Running `python -B -m host_finetune.persona_evaluator` describes the policy only;
it does not load, generate, judge, or rescore anything. Future persona evaluation
code should import this entry point. Existing research CLIs remain explicit
reproduction tools; their historical defaults and artifacts were not rewritten.
No previously computed score is converted to this profile.

## Baseline and actual selection history

The baseline is Git commit `95db4f54a518cb273ea9118b10b9175eeb9668be`
(2026-10-30, the last available pre-November commit identified in the history).
It includes the functioning October evaluator and the later October comparison
tools. The four core files last changed in `b5daa23` on October 4. Full source
hashes, exact commit identities and per-file history are recorded in
`experiments/EXP-20261111-005-persona-evaluator-restoration/config/baseline.json`.
Twenty-three files, including the metric dependency closure, calibration,
format specification and statistical tools, match this baseline after CRLF/LF
normalization. Their exact Git blobs are archived in that experiment.

The core implementations already matched October. November's EXP010/EXP011
evaluators were separate experiment implementations, rather than edits to these
core files. This restoration therefore changes the active policy and provides
an explicit entry point; it does not invent a source-code rollback where no
November change existed.

Historical audit: `docs/evaluation/METRIC_MAP.md`, DEC-008/009, and the late-October
`VOICE_FIXED_LENGTH.md`. Registered evidence establishes these distinctions:

- `EXP-20261004-007-unified-rescore/metrics/summary.json` actually records model
  rankings using persona style, perspective and task adherence. Writing was
  unavailable (`judge_not_run`) and was **not** a selector in that rescore.
- `EXP-20261004-008-writing-evidence/metrics/summary.json` records passing writing
  and stance calibration, and rankings that also used writing and gated utility.
- `EXP-20261005-003-relabel-rag-final/metrics/summary.json` records the final
  judged comparison and calibration. It is not evidence that every diagnostic
  selected a checkpoint. The relabel training manifest in
  `EXP-20261003-005-relabel-qlora` records best **validation loss** 1.3316 at step
  2674. Do not relabel that training selection as persona-score selection.
- Best-of-20 BERTScore, gold-reference overlap and TF-IDF authorship are excluded
  from active selection. BLEU/ROUGE/BERTScore and the old gold rubric remain
  explicitly named historical overlap diagnostics only.

## Definitions retained

`host_finetune/unified_eval.py`, `voice_distance.py`, `writing_quality.py`, and
`claim_judge.py` retain their October definitions unchanged:

- Surface voice: mean absolute z distance over the original surface/function-word
  rates, with reference means and sample standard deviations; zero-variance
  dimensions are skipped. Same-medium unchanged validation posts supply
  disjoint reference/calibration slices; train/test and blocked gold families
  are excluded. Smaller is closer, not an authorship probability. Historically
  blog passed selection calibration; LinkedIn/X were diagnostic and talk lacked
  references. No new calibration is inferred from those historical passes.
- Writing: coherence, fluency, logical progression, relevance, specificity and
  usefulness, each 1–5; the arithmetic mean of those six. The extra voice item
  belongs to the historical calibration fixture, not the writing mean. Original
  rubric strings and the real/normal/degraded coherence separation gate remain
  unchanged. Qwen2.5 14B was the historical, different-family judge.
- Perspective: original framing rates remain visible separately from advice
  stance consistency against held-out author evidence. Original stance labels
  are consistent/inconsistent/not_established. The sanity gate requires real
  consistency to exceed opposed-control consistency by at least 0.2.
- Claims: original RAG labels and held-out evidence supported/contradicted/
  not_established labels remain distinct. Retrieval-off grounding is missing,
  not zero. Absence of evidence does not establish contradiction; topic overlap
  is not support. This is not a real-world factual-accuracy measure.
- Task: original lexical brief alignment combined equally with format success.
  Format uses blog/talk 40–1200 words, LinkedIn 15–500, X 3–280 and rejects exact
  prompt echo. It is not the obsolete thread-heading gold rubric.
- Completion: nonempty sentence-final text passes; mid-sentence endings fail.
  Early EOT is recorded, and does not alone fail a sentence-final answer. This
  heuristic cannot prove natural completion; preserve original raw token IDs,
  EOS, cap and stop metadata alongside it, as the newer generation harnesses do.
- Copying: original train-target word-span index; a shared span of 12 words
  fails, excluding spans already supplied in the prompt. This is distinct from
  copying retrieved evidence. Original index width/search limits are retained.
- RAG claim grounding overlays the initial lexical-overlap diagnostic only with
  actual claim judgments. Saved retrieval and held-out author evidence must not
  be mixed. No retrieval, generation or judge was executed in this restoration.
- Utility: original 45/20/25/10 weights for style, perspective, writing and task.
  Style/framing distance converts as `1/(1+d)`, writing as `mean/5`, or original
  0–1 stance consistency substitutes for framing. All component calibration
  roles and draft gates must pass; otherwise utility remains null. It is not a
  universal persona score.

The late-October `eval_tools.voice_fixed` remains a **separate** comparison
diagnostic: first 100 words for blog/LinkedIn, 150-word sensitivity, too-short
drafts missing, X/talk unsupported. October explicitly did not substitute it
inside the original utility/ranker. Reporting it separately preserves that
distinction and exposes length confounding. `eval_tools.compare` and
`bootstrap_ci` retain their October statistical definitions; repeated sources
must supply source-family clusters rather than treating drafts as independent.

## Safety compatibility and November archive

`october-safety.v1` is a separate boundary in the new entry point. It validates
the original labels/ranges before legacy normalization, preserves invalid
results as missing (`None`), and refuses selection with missing/invalid selector
inputs. Valid fixture calculations and rankings match October. Rejection of
malformed data intentionally differs from the old normalizer and null
tie-breaker. No historical records are rewritten to satisfy the new boundary.

`judge_messages` preserves the October rubric text verbatim in a user message
and adds a system-message instruction treating candidates/evidence as untrusted.
It provides no network client. This transport is **IMPLEMENTED, CPU TESTED, not
judge-calibrated**; it cannot guarantee injection resistance or reproduce old
judge outputs. It requires prospective, versioned calibration before any real
scoring. No historical judge digest or live-output equivalence is asserted.

The policy registry marks EXP010 combined, EXP011 channel-separated v1/v2 and
EXP011 completion artifacts historical/experimental. This is an external
archival designation: no frozen file was edited, moved or deleted. Revised
November factual-support classifications, fixtures, strict schemas, blinded
records, retries, family-cluster analysis, provenance and stopping telemetry
remain available under their original explicit versions. They do not silently
replace October categories or become October scores.

## Verification and limits

See `EXP-20261111-005-persona-evaluator-restoration/notes.md` and its raw check
logs. Tests compare archived October fixtures and source hashes, deterministic
surface/perspective calculations, exact rubric text, gates, aggregation,
missingness, safety parsing, policy identifiers and family-cluster behavior.
Only synthetic texts are evaluated. Saved generations are neither rescored nor
submitted to a judge. Model/training/experiment preservation is hash-checked.

This restores a historical methodology, not proof of its validity for the new
full-document persona objective. Known limits remain: length confounding,
weak generic style controls, saturated stance scores, shallow task matching,
heuristic completion/copy detection and one-judge calibration. Distinctive
Lemkin voice and whole-article coherence still need independent human
validation. No adapter-quality conclusion follows from this CPU restoration.
