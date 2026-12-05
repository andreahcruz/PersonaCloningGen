# Evaluation protocol

Use `host_finetune.persona_evaluator`. The active profile is `october-2026.v1`, baseline commit `95db4f54a518cb273ea9118b10b9175eeb9668be`, core schema `unified_eval.v1`.

`handoffs/colab_research/shared/evaluation.py` imports that module. It does not restate the distance formulas. Notebooks call this wrapper or the module itself.

## Definitions that stay fixed

- Surface style: mean absolute z distance to disjoint same-medium validation references. Smaller is closer. It is not an authorship probability.
- Writing: mean of coherence, fluency, logical progression, relevance, specificity, and usefulness, each 1–5, only when a calibrated judge is part of the run.
- Perspective: framing distance and stance labels `consistent`, `inconsistent`, and `not_established`.
- Claims: retrieval-off grounding is missing, not zero. Topic overlap is not support.
- Completion and copying: the October rules in `docs/evaluation/ACTIVE_PERSONA_EVALUATOR.md`.

Historical Qwen2.5 14B judgments are not automatically valid for a new Colab judge. A new judge needs its own calibration. Do not edit the rubric so a run passes.

## Controls

- Default control: checkpoint 250, one-line blog prompt, retrieval off, temperature 0.7, top-p 0.9, repetition penalty 1.15.
- Development texts: validation titles. The 12-title panel used in `EXP-20261121-007` and `EXP-20261122-001` is a known development panel. Extending it requires a written id list.
- Closed: `FROZEN_TEST_SAMPLE.jsonl` and the drafts in `EXP-20261121-008`. Do not use them to pick a prompt, a retrieved document, or a checkpoint.
- Held-out targets are not training rows and not retrieval sources.
- Keep document-family and near-duplicate isolation from the family split.

## Known limits

- The 30-topic gold set was reused and has training-family exposure.
- The 32-topic test was spent. Its paired intervals are evidence about that comparison, not a tuning target.
- Repeated prompts and length can confound style distance. `EXP-20261121-007` recorded longer checkpoint-250 drafts than the base model.
- Instruction-judge calibration history is separate from `october-2026.v1`. Do not merge those scores.
- Early end-of-text and the 2,008-token cap both occurred in measured runs. Record stop reason, token count, and cap.

## Result contract

`shared/reporting.py` writes `result.json` with the fields in `colab-research-result.v1`: experiment id, method id, git commit, dirty flag, paper, fidelity, model revision, adapter hash, dataset version, split hashes, configuration, seed, hardware, training, generation, raw outputs, aggregate metrics, runtime, errors, and limitations.

`aggregate_metrics` stays null until `persona_evaluator` produces them. Uncertainty uses `eval_tools.bootstrap_ci.summarize_paired` with source-family clusters when the scores are real.

A finished measurement also needs a new `experiments/EXP-*` manifest. This handoff directory is the working area, not a substitute for that manifest.
