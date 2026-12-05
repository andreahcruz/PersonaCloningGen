# Recommended next experiment

Do not start this run from this review. Checkpoint 250 stays the deployed adapter until the promotion rule below fires.

## Why this experiment, and not another fine-tune of the same kind

One-epoch and three-epoch title-only blog SFT already tied checkpoint 250 on style and perspective (`EXP-20261118-001`, `EXP-20261118-002`). Seed 43 reproduced the original loss and the pooled voice scores (`EXP-20261118-003`). Another pass over headlines will spend the held-out blog test sample to reconfirm a tie.

The untested lever is the information in the prompt. The loss currently reconstructs an article from a title (`instruction_for` in `host_finetune/sft_chunk_utils.py`). Held-out drafts invent citation-shaped strings (`EXP-20261117-008`). This experiment asks whether licensing those facts in the user turn changes that behavior, with a matched title-only continuation so extra gradient steps are not mistaken for the brief.

A pure evaluation pass on saved drafts (ranked opportunity 2) should be implemented in the same change set as the scorer for this run, before any training launch. It is not a substitute for the run. The citation audit already shows the failure. The missing piece is a training contrast.

## Hypothesis

On conventional blog posts, assistant-only cross-entropy from a publication title rewards tokens the title does not determine. Replacing that user turn with the title plus a deterministic extractive brief (numbers and proper names from the target, not sentences), and training a short continuation from checkpoint 250, will lower the rate of unsupported numbers and links when the same kind of brief is supplied at inference, without a material October-style regression. Title-only inference may not improve. That split is part of the result, not a nuisance.

## Baseline

Frozen checkpoint 250, hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, generated under the same decoding settings as the new arms. No regeneration of historical October rows.

Control arm A: continued SFT from that checkpoint on title-only prompts, same documents, same step count, same learning rate as arm B. Arm A is the control for "more training." Arm B is the only intervention.

## One intervention

Arm B's user text. Nothing else.

Held fixed against arm A: initialization (checkpoint 250), documents, targets, order, rank 16, alpha 32, dropout 0, seven target modules, NF4, assistant-only token-mean loss, microbatch 1, accumulation 16, clip 0.3, seed, step count, and the chat template. No openings-only or social mixture change. No new rewriter.

Brief rule, frozen before training: extract digit-containing tokens and capitalized multi-word names with a deterministic script; cap the list; do not paste a sentence of more than a few tokens; drop a training row if any brief item is a 12-word span of the target (reuse the spirit of the `prepare.py` overlap screen). Dear SaaStr rows use the same extractor so the arm difference is not "we also changed the stratum mix."

## Data and holdout

Train rows: the train-only blog set from `EXP-20261118-001` (1,829 documents, validation and test families excluded, 23 near-duplicates already removed). Complete-article visits only, one each. Do not add the 3,430 opening and continuation visits; that would change the task mix.

Validation for the stopping check: the existing 32 prompts from `EXP-20261118-001` (16 Dear SaaStr, 16 conventional). They have been used for selection. They may stop a bad run. They may not promote a model.

Confirmation, scored once: the frozen unused blog test sample named in `EXP-20261118-001/FINAL_HELDOUT_TEST.md` (16 Dear SaaStr and 16 conventional titles, families absent from the training visits and from the 32). The seed-43 handoff says not to spend it on another seed. Spending it here is the point of having held it. One shot, after the validation gate.

Social prompts are not in the primary endpoint. A handful of the old generic LinkedIn and X lines can be generated as a described side check for stock openings. They are not topics.

## Decoding

Temperature 0.7, top-p 0.9, repetition penalty 1.15, 2,008 new tokens, retrieval off, seed 42. Same as `EXP-20261118-001`. Two inference conditions for every prompt: title only, and title plus a brief built from the held-out source. The held-out brief is evaluation-only. It is not a training row. Log it in the manifest so the leak is explicit and confined to inference.

## Primary metrics

Pre-register the scorer before training. Do not edit `october-2026.v1`.

1. Unsupported-number rate and unsupported-link rate, defined as counts of numeric literals and of URL/`t.co`/`@handle` strings in the draft that do not appear in the user turn. Primary contrast: arm B minus arm A in the brief-present condition, on the 32 validation prompts, pooled and by stratum.
2. The same rates in the title-only condition. This is a co-primary description, not a second chance to win. If only the brief-present condition improves, the result is "the model uses a brief," which is still a product result.
3. Guardrails: October full-draft style and perspective versus checkpoint 250; first-200-word style; sentence-final rate; October 12-word copy failures; stock-opening rate.

## Budget and reproducibility

Sixty optimizer steps per arm. Warmup 2 steps. Peak learning rate 1e-5, cosine, not 1e-4. The lower rate is part of "short continuation from a finished adapter," and it is applied to both arms so it is not the intervention. If host RAM stops the run, resume from the saved optimizer state inside the same arm. Do not extend past 60 steps to "finish the epoch."

Record the usual manifest fields: git commit, dirty flag, dataset hash, adapter hash of the initialization, brief-extractor version, seed, command, and the eval-file hashes. `python -m project_pm check-manifest` on the new experiment directory before any score is treated as a result.

Expected wall clock: a few hours per arm of training if long articles keep the historical throughput near 700 supervised tokens per second, plus about 90 minutes of validation generation per arm per condition if the pattern of `EXP-20261118-001` holds (93.5 minutes for 32 drafts at 2,008 tokens). Plan for host-RAM restarts. Do not start both arms in one process.

## Stopping rule

Stop an arm if host RAM cannot be resumed inside the 60-step cap. On validation, after both arms exist:

- If arm B's brief-present unsupported-link rate and unsupported-number rate are not both lower than arm A's, and October style has not improved, stop. Do not generate the test sample.
- If October style for arm B versus checkpoint 250 is worse by more than 0.05 and the interval excludes zero, stop, even if invention falls.
- If the brief fails the 12-word overlap screen on more than a pre-registered fraction of train rows, the extractor is wrong. Fix the extractor in a new experiment id. Do not retune it after seeing scores.

## Promotion

Promote arm B over checkpoint 250 only if, on the untouched 32-title test sample, all of the following hold:

- Brief-present unsupported-number rate and unsupported-link rate are lower than checkpoint 250 and lower than arm A, with paired intervals that exclude zero.
- Title-only October style and perspective intervals against checkpoint 250 are not worse than +0.05 at the bound that would indicate a regression above 0.02 (the same shape of rule as `EXP-20261118-001`).
- Copy-failure count does not rise.
- Stock-opening rate does not rise on the side social check.

Otherwise keep checkpoint 250. A brief-present-only win is recorded as a conditional generator: usable when the user supplies facts, not a replacement for title-only deployment.

## What this will not answer

It will not produce a better X or LinkedIn model. It will not test DPO, rank, or EchoSign holdout. If it fails, the next candidate is the EchoSign article holdout or prefix preference, not a third title-only epoch.
