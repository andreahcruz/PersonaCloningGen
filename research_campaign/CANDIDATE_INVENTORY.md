# Candidate inventory

Scores from different tasks are not ranked against each other. A full-article October distance is not comparable to a 48-token or 192-token distance. Nothing here is promoted. The development panel has already been used.

## Full-article generation

Checkpoint 250 stays the selected generator. Adapter `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. It was not modified.

The 12-pair DPO adapter remains the leading unconfirmed candidate. Adapter `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025`. On the reused 24 development titles, DPO minus checkpoint 250 is −0.067 on full style, interval [−0.121, −0.023], and −0.142 on perspective, interval [−0.225, −0.058]. The checkpoint-rejection adapter and the 32-pair adapter did not improve it. There is still no untouched confirmation panel, so this result stays exploratory.

Critique-Post-Edit does not join that comparison. On the same 24 titles, every paired style and perspective interval against checkpoint 250 includes zero. The four-title hybrid perspective gain does not persist. See `experiments/EXP-20261125-016-cpe-panel/CRITIQUE_POST_EDIT_FULL_RESULTS.md`.

The content-reverse and title-only adapters, with or without train-only notes, do not beat checkpoint 250 on the measurements in `experiments/EXP-20261125-020-panza-blog/PANZA_BLOG_ADAPTATION.md`.

EDITORS, RAFT, and StyleAdaptedLM stay archived or closed. They are not reopened.

## Short-passage style transfer

TinyStyler’s official rewriter remains closer than the 60-step author fine-tune on the six short passages already scored (2.555 versus 1.634). That fine-tune is not a full-article candidate.

AuthorMix’s learned two-author mix, ASTRAPOP’s preference update, and Liu’s name-masked LoRA did not produce a short-passage improvement over their controls. Liu is a bounded negative adaptation: masking did not reduce name mentions, and both adapters were farther than checkpoint 250 on 128-token drafts.

## Inference-time steering

Predicted steering does not join a future independent evaluation. At 192 greedy tokens the saved vector is repetitive on all four scored titles, and transferring it onto checkpoint 250 makes those drafts farther and repetitive. The earlier 48-token style of 2.803 versus 4.062 does not survive the longer budget.

Content-matched contrastive steering at the frozen strength 0.4 no longer collapses to an empty draft. On the same four titles its style is 3.061 versus 2.813 with no steering. That is not an improvement. The unmatched direction is closer on style and lower on topic. It is a control, not a selected method.

Konen’s earlier full-strength vector remains a collapse result and was not rerun.

## Retrieval and evidence

Train-only BM25 notes on eight titles do not improve full-article style for checkpoint 250 or the content-reverse adapter. Dense retrieval remains the earlier negative control. These components stay available for a factual-support study. They are not style candidates.

## Auxiliary evaluators

The October style and perspective functions stay frozen.

OSST is an exploratory probability score in `EXP-20261125-019`. On one clean pair it ranks a second Lemkin passage above Twain. It disagrees with October style and with Wegmann cosine, and the eight-word slice is contaminated by a reused neutral text. It does not replace October and it is not a generator.

The Patel linear head does not separate authentic Lemkin, paraphrases, Twain, or model drafts. It is not an evaluator to add.

## Implementation-only artifacts

The predicted-LoRA hypernetwork propagates a gradient, changes logits by a maximum absolute 0.281 with the saved factors, and reloads. A Lemkin-only repeat fit barely changes when the author embedding is swapped for Twain. That is mechanism evidence, not generation evidence.

The three Critique-Post-Edit adapters remain saved. Their training run is not a result beyond the 24-title panel above.

## What a later independent comparison may include

Checkpoint 250 and the 12-pair DPO adapter. Predicted steering and Critique-Post-Edit do not merit a slot on the measurements in this session. No candidate is promoted on the reused development titles. Scoring waits for the quarantined corpus in `research_campaign/INDEPENDENT_EVALUATION_ACQUISITION_PLAN.md`.
