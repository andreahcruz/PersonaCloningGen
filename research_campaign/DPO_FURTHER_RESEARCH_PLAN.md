# Further DPO research

No training run is authorized by this plan. The next measurement is the existing 12-pair adapter under `DPO_VALIDATION_PROTOCOL.md`. New DPO training, if a later decision allows it, uses train articles and the development panel only. It does not read the confirmation panel.

## Exact configuration of EXP-20261124-001

The run is `experiments/EXP-20261124-001-authentic-dpo`. The manifest timestamp is 2026-11-24T17:50:00-08:00. Git commit `2793adef040fa4461931ecd5c5ceb32bf390fc6e`, dirty worktree. The scored adapter directory hash is `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025`. Checkpoint 250 was hashed before and after and stayed `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

| Setting | Value |
| --- | --- |
| Initialization | A saved copy of checkpoint 250, rank 16, alpha 32, dropout 0, seven attention and MLP targets |
| Reference policy | The same frozen adapter. Completion log probabilities were cached before any update. Step 0 matched the cache with difference 0 |
| Chosen text | Twelve authentic train articles, stride-sampled after excluding development ids, confirmation ids, the 32-topic test, `blog:1`, and guest-post titles |
| Rejected text | Pinned-base answers to the same title instruction, capped at 768 new tokens. The checkpoint-250 rejections were built and were not the training objective |
| Loss | DPO logistic loss, beta 0.1, completion tokens only |
| Optimizer | AdamW, learning rate 5e-6, library default weight decay 0.01 |
| Steps | 24, one pair per step, so each of the 12 pairs is used twice |
| Length | Prompt plus completion truncated to 896 tokens. The prompt is kept |
| Seed recorded on the manifest | 298. The training loop does not call a manual torch seed. Score intervals and topic generation use 298 and the frozen topic seeds |
| Evaluation | The 24 development titles. Not registered as a selection screen |

The final DPO loss was about 0. That is a fit to 12 truncated pairs. `blog:236` has 3,975 words, so length remains mixed into the preference. The matched continued-SFT adapter, hash `e9b6905c01ec7f48103febf65367fcabd173015059c90c98d70b014969917fdc`, used the same chosen rows and step count and did not reproduce the DPO movement.

## What has been tested

On this authentic-article recipe, only the following changes exist:

- Rejection source. `EXP-20261125-001` trained the same 12 articles with checkpoint-250 rejections, still at beta 0.1, learning rate 5e-6, 24 steps, and 896 tokens. On the development screen it did not improve style or perspective and raised the citation-artifact rate to 0.50. The original base-rejection adapter stayed the queued candidate.
- Pair count at a fixed step budget. `EXP-20261125-002` nested 20 more train articles under the original 12 and still took 24 steps. On the development screen, perspective moved farther from the author than the 12-pair adapter, and the full-style interval against checkpoint 250 included zero. A 64-pair run was not launched.

Both of those screens used the development titles. They are exploratory. They are not confirmation.

AstraPOP (`EXP-20261125-006`) is a different recipe: paraphrase pairs, beta 0.5, learning rate 2e-6, 16 steps, and short greedy outputs. It is not a test of the factors below.

## What has not been tested

- Any beta other than 0.1 on the authentic-article pairs.
- Any learning rate other than 5e-6.
- Any step count other than 24.
- A second optimizer seed. The recorded manifest seed was not applied inside the training loop, and no seed replicate exists.
- A different 12-pair subset. The only sets are the original stride sample and the nested 32.
- Fixed-epoch scaling. The 32-pair run held the step count fixed, so added pairs reduced how often each pair was seen. A run that keeps one epoch as the pair count grows was not done.
- Any truncation length other than 896.
- Length-controlled preferences. Chosen and rejected texts were not matched to a common length, and the long chosen article was not removed.
- A training mixture that separates Dear SaaStr from conventional articles. The development-panel split in `EXP-20261125-001` is a score table, not a training experiment. On that table, Dear SaaStr full style moved closer with a length interval that included zero. Conventional full style included zero, and the perspective movement came with much longer drafts.

## Order, if more training is later authorized

1. Finish the confirmation comparison of the existing 12-pair adapter before changing the recipe.
2. If that result is unresolved or unfavorable, the first controlled change is one factor at a time, with the original 12-pair adapter and the continued-SFT pattern as the comparisons.
3. Prefer a length-controlled rebuild of the same 12 chosen articles before a larger pair count. The known confounder is already measured.
4. A step-count or beta change comes before a new subset. A seed replicate of the unchanged recipe comes before a claim that the result is stable.
5. Fixed-step and fixed-epoch scaling are separate experiments. Do not change both the pair count and the step count in one run.
6. Dear SaaStr and conventional articles can be a predeclared development cut. They are not a reason to train on confirmation titles.
7. Development titles may be used to discard a broken run. They may not be used to pick the winner that is then reported as confirmation. Confirmation stays unread by training.
