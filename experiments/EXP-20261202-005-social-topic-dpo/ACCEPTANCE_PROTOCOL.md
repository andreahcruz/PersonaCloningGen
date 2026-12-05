# Development acceptance protocol

Registered before the preference update is trained. These rules are not revised after a checkpoint is scored.

## Panels

Panel A is the existing ten X and ten LinkedIn confirmation requests from EXP-20261202-003. Step 735 outputs already generated on the direct template, temperature 0.7, top-p 0.9, repetition penalty 1.15, and the 4,096-token budget are the baseline. They are a regression check. They are not untouched evaluation material, and they are not preference-training data.

Panel B is `config/panel_b.json`. Ten subjects, one X post and one LinkedIn post each. Seeds 2988102 and 2988103. Four subjects, pipeline, quiet, annual, and demo, also get seed+17. Step 735 baselines for Panel B are generated before any new checkpoint is scored. The same seeds and instructions are then used for the new checkpoints.

## Inference

Direct Llama-3 chat template, `tokenize=True`, one beginning-of-sequence token, end ids 128009 and 128001, no 128008. Temperature 0.7, top-p 0.9, repetition penalty 1.15, natural end of sequence, 4,096 total tokens, output budget 4,096 minus the prompt. No retrieval and no character truncation.

## Metrics

Each draft is scored with completion-assessment.v2 for completion and with the platform character limit as its own field. Style distance is reported for every draft and again for finished drafts. Topic codes are one reading with the five categories: direct, partial, neighboring, unrelated, ambiguous. Joint success is finished, inside the platform limit, and direct. A lexical hit is not a direct answer.

Candidate names are concealed during that reading.

## How a checkpoint is chosen

Intermediate checkpoints at about 25, 50, 75, and 100 percent are screened on four Panel B subjects: pipeline, quiet, annual, and demo, both mediums, the primary seed only. That is eight drafts per checkpoint.

The screen keeps a checkpoint only if all four X drafts finish and all four are inside 280 characters. Among those, the strongest is the one with the most direct X drafts, then the most direct LinkedIn drafts, then the higher joint count. One checkpoint is sent to the full panels. The other checkpoints are not rescored to change that choice.

## Acceptance

On Panel A, X completion and X character compliance must both stay 10/10. Direct X answers must rise above 4/10. The practical target is at least 7/10 direct, and joint success above 4/10.

Panel B must move the same direction: more direct X answers than the step 735 baseline on that panel, with X completion and character compliance no worse than that baseline.

LinkedIn on both panels must not lose more than one finished draft and must not lose more than one direct draft relative to step 735. Joint LinkedIn success must not fall.

Style is a regression check, not a selection score. A candidate that is more than 0.05 farther than step 735 on the all-draft mean of a medium is a regression even if topic improves. The 0.05 band is the gap already seen between all-draft and finished-only LinkedIn style on the confirmation set (0.591 versus 0.534).

These thresholds select a development checkpoint. They are not a claim about the reserved sets.

If the full-panel candidate misses any acceptance line, step 735 stays the social adapter. A second training campaign is not started.
