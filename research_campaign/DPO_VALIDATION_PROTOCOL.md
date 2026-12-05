# DPO validation protocol

The single authorized run is `experiments/EXP-20261126-001-dpo-confirmation`. The confirmation panel is consumed. Do not generate on it again.

Written on 2026-11-26, before any generation on the released confirmation panel. No arm was scored while this protocol was written.

The panel and the release are `CONFIRMATION_REASSIGNMENT_PROPOSAL.md`. The inference lock is `FINAL_CANDIDATE_LOCK.json`. Settings below are copied from that lock and are not changed after the first score.

## Arms

A. Pinned base Llama 3.1 8B Instruct, 4-bit snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`, no adapter.

B. Checkpoint 250, safetensors SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

C. The original 12-pair DPO adapter from `experiments/EXP-20261124-001-authentic-dpo/raw/dpo_adapter`, directory SHA-256 `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025`.

No other adapter is an arm. The continued-SFT control, the 32-pair DPO adapter, and the checkpoint-250-rejection DPO adapter stay out.

## Panel

Use all 24 `confirmation` rows, in file order. One row is one family. The instruction already stored on the row is the one-line blog instruction. The chat template is `tokenizer.apply_chat_template` with one user message and `add_generation_prompt` true. Decoding is temperature 0.7, top-p 0.9, repetition penalty 1.15, and 2008 new tokens. The seed is the integer stored on that row. Seeds are not searched.

Retrieval, persona, and the format block are off. The loader is the locked 4-bit NF4 path. Do not import Unsloth in the scoring process.

## Measurements

Primary, in this order:

1. Full-article October style distance.
2. First-200-word style distance.
3. October perspective distance.

Lower is closer to the train reference profile. A fixed-length score is missing when the draft has fewer words than the cutoff. Missing scores are skipped. They are not filled with zero.

Secondary:

- First-400-word style, on drafts with at least 400 words.
- Topic coverage.
- Sentence-final completion.
- Repetition.
- Output length in words.
- Citation artifacts.
- Source 8-gram overlap with the reference article.
- Counts of numbers that do not appear in the title.

Grounding, source overlap, and numerical counts are descriptive. They do not reject an arm by themselves. Perspective distance is a stylometric proxy. It is not evidence that a draft agrees with Jason Lemkin. Style distance is not factual correctness.

The October style and perspective profiles stay the frozen train profiles from `load_reference_texts(40)`. They are not rebuilt from confirmation articles.

## Comparison, chosen before any score

Pair drafts by source id. For the DPO adapter and for any later reading of the base, the difference is that arm minus checkpoint 250. The base contrast that describes checkpoint 250 is checkpoint 250 minus the base. Summarize with `eval_tools.bootstrap_ci.summarize_paired`, 10,000 resamples, 95 percent interval, seed 298. Report the mean, the interval, and the number of paired titles.

Three primary metrics and two contrasts make six primary intervals. Report all six. Do not drop one because its interval is the narrowest, and do not add a primary metric after seeing the table. There is no multiplicity adjustment: this project has used unadjusted paired intervals, and changing that after the fact would be a new analysis. An interval that excludes zero is a finding for that one metric. It is not an overall win. An interval that includes zero is unresolved. It is not evidence that the arms are the same.

A candidate is described as closer on a primary metric only when its interval lies entirely on the closer side of zero.

Incomplete generations stay in the table. A draft with no text is incomplete. Its style and perspective are missing. They are not imputed.

## Predeclared secondary cuts

These cuts are reported. They do not replace the 24-pair primary intervals and they cannot promote a model.

- Dear SaaStr versus conventional, 12 titles each, using the stratum already stored on the row.
- Previously generated versus not. Twelve families already have checkpoint 250 generations in earlier experiments: `blog:1186`, `blog:1373`, `blog:1402`, `blog:1423`, `blog:1436`, `blog:1438`, `blog:1473`, `blog:1569`, `blog:1613`, `blog:167`, `blog:1689`, and `blog:169`. The other twelve do not. Eleven of the previously generated families are Dear SaaStr, so this cut is not a format comparison.

## Power

Twenty-four paired titles can detect a difference only when it is large relative to the title-to-title spread. On the development panel, the same bootstrap resolved a full-style mean near 0.07 and did not resolve a first-200-word mean near 0.025. A 12-title cut is weaker than the full panel. A wide interval is an expected result. It is not a reason to add titles, change decoding, or rerun the seed.

## Selection and stopping

This protocol does not promote a model. Checkpoint 250 remains selected unless a later decision, written after this single run, says otherwise. The run is not repeated to repair a disappointing arm. Negative results are reported next to positive ones.

No training, reward fitting, or prompt edit may read these generations after the run starts. Further DPO development, if it is authorized later, uses training and development material only, as in `DPO_FURTHER_RESEARCH_PLAN.md`.
