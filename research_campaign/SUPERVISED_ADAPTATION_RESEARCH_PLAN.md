# Supervised adaptation plan

Written before the GPU training steps. Pass 2 stays the operational adapter. Training writes only under `experiments/EXP-20261201-003-mixed-sft/raw/`.

## What is being learned

Preservation rows keep the historical instructions and the authentic posts. Topic rows add a short closed-vocabulary subject for X and LinkedIn when the post supports that subject and the subject is not a sentence from the post. This is a documented training-data exception to DEC-038's ban on target-derived topics: the label is a two-to-four-word theme, not a restatement of the post's argument. Evaluation requests are written separately and are not copied from those targets.

Authentic independent facts that are also true of the target, without being mined from the target, are not available in this corpus. Optional format notes may sit in a system message on some preservation rows so a system message is not new at inference. Exact numerical following is a separate synthetic file. It is not in the first authentic candidate. A short synthetic branch runs only from a fresh pass-2 copy, and only if the authentic candidate still misses supplied figures.

## Mixture

The mixture is set by token mass, not by the old 40/30/30 example sketch. Long blogs would own the loss if every blog were kept. The builder keeps every train-split X and LinkedIn row that fits, adds a topic row when a theme matches, and caps complete blogs, openings, and continuations that fit in the chosen sequence. Rows that do not fit are dropped and counted. They are not truncated.

Frozen development and confirmation group ids are excluded so those families are not fitting data. The 64-title panel, the 376 reserved families, and the October social reserves are not read.

## Training budget

Sequence length is whichever of 1,024 and 2,048 completes one optimizer step without shared memory. The learning-rate screen is 16 optimizer steps, accumulation 4, from the same pass-2 copy and the same example order, at 5e-7, 2e-6, and 1e-5. Each probe reloads the copy. The rate is not chosen by the fastest loss drop alone. A probe that spikes the gradient norm or cannot generate a finite blog continuation is rejected.

The authentic candidate then trains at the selected rate for up to 200 optimizer steps, with checkpoints at 50, 100, and 200. Stop earlier if the loss is non-finite or memory spills. A preservation-only 40-step probe uses the same rate and the preservation rows only, so a blog regression can be compared with the topic rows present and absent.

## Acceptance counts, frozen before training

These replace the 80 percent gates. The panel is too small for a percentage threshold.

- Three fresh conventional blogs, `development:11`, `development:14`, and `development:16`, historical instruction, topic seeds. Mean style distance no more than 0.05 worse than pass 2 on the same three prompts.
- Four fresh X prompts and two fresh LinkedIn prompts, listed in the training config. At least three of the four X drafts end on EOS and have fewer characters than the matched pass-2 draft.
- Four fresh figure prompts, companies Pellucid Systems and Redcedar HQ, not used in training. At least three contain the supplied figure and do not replace it with a different ARR or churn number.
- No promotion unless those counts are met. Pass 2 remains operational otherwise.

Decoding for this comparison stays temperature 0.7, top-p 0.9, repetition penalty 1.15, closeout tokenization, natural EOS, and the 4,096-token total policy.
