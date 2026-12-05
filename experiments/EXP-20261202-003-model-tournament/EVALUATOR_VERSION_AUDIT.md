# Evaluator version audit

The tournament uses `completion-assessment.v2` in `host_finetune/completion_assessment.py`. That file is untracked, so Git has no v1 blob to restore. v1 was reconstructed from the pre-overwrite source and saved at `experiments/EXP-20261202-003-model-tournament/config/completion_assessment_v1.py`. The installed module was not overwritten.

## How the versions differ

v1 and v2 share the word floors, the platform character limits, the closing classes, and the rule that a natural end-of-sequence token is not itself completeness. A draft is finished only when the substance check returns ok, the stop is end-of-sequence or a corpus text, and the generator did not hit the token ceiling.

v2 adds one exception, after the length floor and the platform-length check: an X draft whose closing is `short_unpunctuated` or `unpunctuated_prose`, and whose syntax check is complete, is accepted. v1 returns that closing class and does not mark the draft finished.

The older punctuation rule is a third, earlier gate. It lived in the writing-selection scorer and required terminal punctuation plus at least 120 blog words. It is not v1. It is not used in this tournament. Historical files that used it were not rewritten.

## Calibration

Eligible training text only. Reserved evaluation sets were not read. Controlled cases all matched the v2 expectation: a parenthetical blog note is finished, a dangling ending is not, a ceiling hit is not, an unpunctuated X post of sufficient length is finished, a three-word X post is not, an over-length X post is not, and an embed line after a closed sentence is an artifact rather than a fragment. The dangling case has `natural_eos` true and `finished` false.

On claimed authentic text, v2's false-negative rate was 0.0762 across 778 blogs, 400 X posts, and 200 LinkedIn posts. The misses are blog lines classified as a short unpunctuated ending (36), unclosed blog punctuation (12), dangling blog endings (7), X signature lines (9), and LinkedIn prose without a recognized closing (37). v2 does not extend the unpunctuated exception to LinkedIn. Those 37 posts stay visible as `unpunctuated_prose` rather than being folded into a new scorer.

v1 and v2 disagreed on 245 X posts in this sample: 142 `short_unpunctuated` and 103 `unpunctuated_prose`. v2 accepted them and v1 did not. They did not disagree on the blog or LinkedIn claimed texts.

Of 1,200 controlled corruptions, none were accepted when they were supposed to be rejected. One embed-after-sentence case was missed. Platform length remains its own field in the tournament table, separate from the finished flag.

## What was not done

Historical result files were not edited. Rescoring of new generations is written only under this experiment.
