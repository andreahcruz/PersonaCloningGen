# Controlled termination protocol

Experiment `EXP-20261127-002-dpo-controlled-termination`. Exactly one new training run. This is a controlled test of termination preferences. It is not a repair of a demonstrated completion defect. The Qwen judge failed its validity check and is not a gate. Checkpoint 250 stays selected.

## Recorded prior results

Direct DPO from unmodified Llama did not separate from the base model on style or perspective. Its preference-margin contributions were much more balanced than checkpoint-250 DPO, about 0.44 rejected-side versus about 0.95. The Qwen completion judge passed 4 of 7 diagnostic checks and called an authentic ending unresolved. Sentence-final punctuation does not track that judge. Full-document DPO did not improve completion over the matched 896-token arm. The 1e-3 absolute gradient test and the 0.01 relative-L2 gate remain failed.

## Pairs

Twelve pairs, six premature cuts and six redundant continuations, from admitted train-only blogs. Families already used in `pairs_base.jsonl`, `pairs_checkpoint250.jsonl`, the dataset-sensitivity files, the content-matched file, the 32-pair extra file, or the 24 development titles are excluded. Confirmation rows are not read.

Category A rejects a token prefix of the same article, cut inside a clause after a marker such as "because", "although", "which", or "and", with the end-of-turn token supervised at the cut. The chosen text keeps the stored ending and its end-of-turn token. A fragment that is the article's own ending is not used as the rejection.

Category B rejects the same article plus a repeated copy of its concluding sentence or short closing block. The repetition is the whole negative. A new argument is not invented. These negatives also punish repetition, so a gain on this category can be a shortcut around duplicated text rather than a general preference for stopping.

The builder checks that the rejected token ids, before the final end-of-turn token, match the chosen token ids on the shared span, and that neither side is truncated. The context ceiling is the longest packed sequence in the frozen file, not a padded maximum. The file is frozen before training.

## Diagnostics

At least 24 further admitted train families, disjoint from the 12 training families. Articles in those families may already have been in checkpoint 250's SFT data. They are preference-held-out, not globally unseen. Each article supplies an interrupted prefix, an interior sentence boundary, and the natural ending. Unconventional endings are tagged when the stored ending fails the sentence-final rule. The Qwen judge does not label them.

Principal contrasts, fixed in `PREDECLARED_CONTRASTS.json` before training: at step 24 versus the original DPO adapter, end-of-turn probability should fall at the interrupted prefix, the authentic next token there should rise, and end-of-turn probability should rise at the natural ending. A uniform drop at interior boundaries and endings together is not success. Style and perspective means may deteriorate by at most 0.05 relative to the original DPO adapter. That line is descriptive.

## Training

Initial policy and frozen reference: the original DPO adapter, directory hash `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025`. The artifact is loaded and not overwritten. Beta 0.1. AdamW at 5e-6. Twenty-four steps, one pair per step, each pair twice. Dropout 0. Sequence-summed chunked DPO. Checkpoints at steps 6, 12, 18, and 24. Step 0 must have a zero margin.
