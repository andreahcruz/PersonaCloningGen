# Evaluation framework audit

Review date: 2026-11-18. The October 2026 evaluator was not modified. This file says what it can and cannot decide.

## What the active metric is

Verified from `docs/evaluation/ACTIVE_PERSONA_EVALUATOR.md` and `host_finetune/voice_distance.py`.

Style distance is the mean absolute z-score over surface rates: words per sentence, questions, exclamations, contractions, digit characters, first person, punctuation, type-token ratio, paragraphs, and twenty function words, each per 100 words except the length and diversity ratios. Perspective distance is four more rates: second person, advice cues (`should`, `don't`, `the answer`), SaaS lexicon (`arr`, `churn`, `quota`, …), and tradeoff cues (`but`, `however`, `instead`). Smaller is closer. The project text says this is not an authorship probability.

References for the October profile are unchanged validation posts, train rows and gold-overlap families excluded, capped per medium (`held_out_reference_texts`). The profile is split into a reference slice and a calibration slice when there are enough posts.

Writing quality is a six-item 1–5 mean from a Qwen judge, and it has often been withheld because the injection calibration failed (`EXP-20261113-001`, `EXP-20261114-002`). Recent selection has therefore been style and perspective, not the writing rubric.

Task adherence mixes lexical overlap with the brief and a format word-count rule. Copying fails on a 12-word span shared with a training target and absent from the prompt. Completion is sentence-final punctuation; hitting the token cap fails it; early EOT alone does not.

## Length

Verified confounder. The same document states it, and the runs show it.

Type-token ratio falls as drafts get longer. Words per sentence and paragraph rate move with layout. `EXP-20261113-001` made articles 372 words shorter and moved article style closer by 0.065 with an interval excluding zero, while early stops rose. That style "win" is not a writing win. Fixed-length distance (first 100 words) is computed and is not the selector. `EXP-20261116-003` is the cautionary pair: full-text style +0.034 (interval above zero) and first-100-word style +0.005 (interval includes zero). Several retain/reject decisions use the length-sensitive number.

`EXP-20261116-001` is the counterexample that length is not the whole story: the raw-text adapter was shorter and farther on both full text and the first 100 words. Length confounding is real and not universal.

## Repeated prompts counted as topics

Verified. `EXP-20261118-003/MULTIFORMAT_VALIDATION.md` states that the 16 LinkedIn rows and 16 X rows share the generic training instruction. They differ by seed and by the held-out source used for the copy check. They are not 16 topics. The paired bootstrap treats them as independent, so the X interval that excludes zero (style +0.082 [0.020, 0.144] for seed 43) is narrower than a topic-level interval. `EXP-20261113-001` already said X and LinkedIn were one observation each on the older suite.

The 30-topic gold file is a real topic set and is also compromised for generalization claims. `docs/project/state.json` records TASK-002: 184 gold-family rows are training-dataset members. `docs/evaluation/ACTIVE_PERSONA_EVALUATOR.md` says blog style passed historical calibration and LinkedIn/X were diagnostic. Decisions that pool the three formats give the diagnostic arms equal voice with the calibrated one.

## Reference overlap and thin profiles

Verified.

The October reference is validation text, not the test prompt, but it is the same author and the same era as the training corpus. A model that matches function-word rates of SaaStr validation posts will look close even if every anecdote is invented. Nothing in the z-score checks whether a number or a company was licensed by the prompt.

`EXP-20261117-008` refused the legacy corpus profile for the recovered-blog comparison because that profile can include the recovered pool. The replacement conventional reference has 10 articles. The report calls that profile thin and prefers the first-200-word distance. The decision still quotes full-draft style. Dear SaaStr used 343 references. The two strata are not equally measured, and the pooled interval averages them.

## Winner's curse and small screens

Verified procedure, partial mitigation.

`EXP-20261118-002/STYLE_VS_TRAINING_STEPS.md` shows an eight-prompt style screen swinging from 0.896 at step 215 to 0.662 at step 500, with checkpoint 250 at 0.668 on that screen. The frozen rule sent step 429, not step 500, to the 32-prompt suite. On those 32 prompts step 429 is +0.013 style with an interval that includes zero. The screen that looked like a win did not survive the pre-registered checkpoint. That is the selection rule working.

The 32-prompt set is still reused across one-epoch checkpoints, the three-epoch confirmation, and half of the seed-43 blog slice (8 Dear SaaStr and 8 conventional titles "already used in EXP-20261118-001"). Uncertainty intervals do not include selection across steps. A 0.05 promotion rule (`EXP-20261118-001/TRAINING_PLAN.md`) is a useful brake. It is not a power analysis. A real rhetorical improvement smaller than the noise of 32 titles will be called a tie, and checkpoint 250 will be retained.

## Lexical features are not reasoning

Verified by reading the feature list. Strong conclusion about what the score is.

A draft gets closer in perspective by using "you should," "but," and "ARR." It gets closer in style by matching "the" and sentence length. Neither feature reads an argument. The Qwen spot checks agree with the tie when they are run (`EXP-20261117-008`: three votes each way on six valid judgments; `EXP-20261118-003`: three and three) and are not human labels. Writing-quality calibration has been off for the runs that most needed a second opinion.

`numbers_per_100w` is a style feature. The author's essays contain digits. A draft that invents figures can move toward the reference rate. The metric can reward the failure mode the product wants to suppress. That interaction was not measured. Status: strong hypothesis, direct from the feature definition and the citation audit, not from a controlled ablation of the feature.

## Copying and citation checks

Verified, and narrower than they sound.

The October copy gate is a 12-word span against training targets. Later blog runs added an 8-gram overlap with the prompted held-out source and a citation-artifact counter (`EXP-20261118-001`). Those extra checks are how Dear SaaStr copying and fake links became visible. They are not part of `october-2026.v1`. A model can pass the frozen copy gate, fail a reader, and still win or tie on style. Checkpoint 250's copy failures on the October gate are repeatedly zero while citation artifacts are not (`EXP-20261117-008`, `EXP-20261116-003`).

## What to measure without a large annotation project

Recommendation. Keep October frozen. Add automatic side metrics and score them on saved drafts before any new training spends the held-out blog test sample.

1. Unsupported specifics. Count numeric literals, URLs, `@handles`, and `t.co` / `pic.twitter` strings in the draft that do not occur in the prompt. `EXP-20261117-008` already does a version of the link count. Extend it to numbers and names, with a stoplist of tokens that are in the title.
2. Stock-opening rate. Count drafts that begin with a frozen autobiographical pattern ("So I had", EchoSign, Adobe Sign) when that pattern is absent from the prompt. `EXP-20261114-001` and `EXP-20261114-002` already hand-counted this on six prompts. Make it automatic and use it on every saved suite.
3. Length-matched style. Report first-200-word style beside full-draft style whenever mean word count differs. Do not change the October number. Refuse a style "win" whose fixed-length interval includes zero if the word-count interval excludes zero.
4. Topic identity for social. Score social format only on prompts whose topic string differs. The current 16-seed generic LinkedIn/X slice cannot support a topic-adherence claim (`EXP-20261118-003`).
5. One blinded human pass on a fixed 24-draft panel (8 blog, 8 LinkedIn, 8 X), two axes: "sounds like this author's reasoning" and "invents facts the prompt did not supply." That is the calibration the surface metric does not have. It is not hundreds of labels.

Until (1) and (2) are on the promotion rule, further token-mean SFT will keep tying on a metric that saturates once function-word rates match, which is what the one-epoch and three-epoch blog runs already show.
