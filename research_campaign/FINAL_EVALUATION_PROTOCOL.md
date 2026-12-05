# Final evaluation protocol

This protocol is not authorized to run. No arm was scored while it was written. Admission rules below were fixed before any independent outcome exists.

## Arms

A. Pinned base Llama 3.1 8B Instruct, 4-bit snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`, no adapter.

B. Checkpoint 250, safetensors SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

C. The original 12-pair DPO adapter, directory SHA-256 `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025`.

D. A teammate generator only after it satisfies `TEAMMATE_IMPORT_CONTRACT.md`. No teammate arm is admitted now.

The shared prompt, chat template, decoding, seed policy, retrieval, persona, and loader are `FINAL_CANDIDATE_LOCK.json`. Settings are not changed after the first independent score.

## When it may run

DEC-034 releases the 24 confirmation topics for one comparison. That comparison was run once in `experiments/EXP-20261126-001-dpo-confirmation` and the panel is consumed. The 32-topic test and the 24 development titles stay ineligible. A further panel still has to be a new external corpus that has passed authorship and near-duplicate checks. The confirmation generations stay quarantined from training, retrieval, rewards, and prompt edits.

## Sample size

Use every admitted document in the quarantined corpus, at least 24 if that many survive the duplicate checks. Twenty-four matches the development panel's width and is enough for the same paired bootstrap already used in this project. If fewer than 24 survive, report the smaller panel and do not add titles from a reserved split to fill the count. One document per source family. If two URLs share a family, keep one.

## Outcomes

Primary, in this order: full-article October style distance, fixed-200-word style distance, October perspective distance. Lower is closer to the train reference profile. Fixed-length scores that are missing because the draft is too short are skipped, not filled with zero.

Secondary: topic coverage, sentence-final completion, word count, repetition, citation artifacts, source 8-gram overlap with the reference body, counts of numbers that do not appear in the title, and generation latency and peak memory. These do not decide the comparison by themselves.

Perspective distance is a stylometric proxy. It is not evidence that the draft agrees with Jason Lemkin's beliefs. Style distance is not factual correctness, coherence, or authenticity of personal belief. Numerical and source-overlap counts are descriptive.

## Comparison

Pair drafts by source id. The difference is the candidate minus checkpoint 250 for every candidate, and checkpoint 250 minus the base for the selected generator. Summarize with `eval_tools.bootstrap_ci.summarize_paired` and seed 298. Report the mean, the 95 percent interval, and the number of paired titles.

Three primary metrics and two workstation candidates make several looks at one panel. Do not treat the smallest interval as a license to drop the others. A candidate is described as closer on a primary metric only when its interval lies entirely on the closer side of zero. An interval that includes zero is reported as unresolved. It is not a finding of equivalence.

Incomplete generations stay in the table. If a draft has no text, style and perspective are missing for that row and the row counts as incomplete. It is not imputed.

## Selection and stopping

This protocol does not promote a model. Checkpoint 250 remains selected unless a later decision, written after this single run, says otherwise. The run is not repeated to repair a disappointing arm. Decoding, prompts, and seeds stay at the lock. Negative results are reported next to positive ones.

No training, reward fitting, or prompt edit may read these generations after the run starts. A second independent panel would require a new corpus, not a second pass on this one.
