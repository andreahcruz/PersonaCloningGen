# Research results master summary

Checkpoint 250 is the selected adapter because the completed comparisons below did not clear the predeclared improvement rule. That is not a claim that the adapter is optimal in general, and “no demonstrated improvement” is not a claim that a method can never work under a different dataset, prompt, or budget.

Adapter hash: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. The untouched 16+16 blog test was not a generation input in these runs. Intervals below are copied from the named experiment write-ups. This file does not rescore them.

## Successfully executed experiments

### Original checkpoint-250 multitask QLoRA

Hypothesis: a multitask QLoRA continuation on train-only Lemkin text can produce a usable author-style generator.

Method: QLoRA, rank 16, 250 optimizer steps, 16 examples per step, in `EXP-20261111-010-multitask-training`.

Dataset: first 4,000 rows of that run’s execution file. 1,600 complete articles, 800 openings, 600 continuations, 300 LinkedIn posts, 700 X posts. Supervised tokens 2,986,457. Social instructions are two generic strings.

Comparison: this adapter became the reference. The base-model contrast is the retrieval-off October panel in `EXP-20261119-001`, where base-model style was about +1.14 farther and the screening interval excluded zero.

Outcome: validation loss at step 250 is 2.704. Later runs did not replace it.

Limitations: 1,096 documents repeat across task families, and 350 complete articles do not end on a sentence. The mixture was not a controlled contrast against a blog-only file of the same length.

Implication: keep it as the comparison baseline. Do not describe it as globally optimal.

### Base-model comparison

Hypothesis: the base Llama 3.1 8B Instruct model, with the same one-line prompt, is already close enough that the adapter is unnecessary.

Method and sample: `EXP-20261119-001`, retrieval off, inside the 312-draft crossover.

Outcome: checkpoint 250 had the best mean October style with retrieval off (screening 0.692, confirmation 0.723). The base model was farther on style.

Implication: the live demo should show the adapter against the base model using saved scored outputs, not a new unscored sample presented as a win.

### Blog-only continuation

Hypothesis: more title-to-article training on the admitted blogs moves October style past checkpoint 250.

Method: `EXP-20261118-001`, continued from checkpoint 250 on 1,829 train-owned blogs. Steps 50, 100, 150, 200, and 215. The frozen 0.05 rule was unchanged.

Dataset: 3,430 visit rows, SHA-256 `83f55df4c82623a7ffe422fcbd68a35bc295d6fcf42101558f1ab4950776718a`. Training loss moved from 2.318 in the first 50 steps to 2.025 over steps 151–215.

Outcome: step 215 was the closest and failed the 0.05 rule. Intervals include no difference. Dear SaaStr source copying rose. Hash `2f1fa7001d63e3a13affcc1150201572a04209c2a2feaa48cd0dd9d6b8869702` was not promoted.

Implication: additional title-to-article steps on this file are not a reason to replace checkpoint 250.

### Three-epoch blog training

Hypothesis: up to three passes over the same 3,430 visits improve style and perspective.

Method: `EXP-20261118-002`, fresh LoRA, 644-step cosine. Confirmation used the 32 frozen validation prompts, not the test file.

Outcome: validation loss 2.140 at step 100, 2.055 at step 429, about 2.071 by step 644. Step 429 versus checkpoint 250 is style +0.013 [−0.065, 0.102] and perspective +0.024 [−0.102, 0.148]. Citation artifacts rose by 0.125 [0.031, 0.250]. Do not promote `bf5e7cc31760da17dbb1b09a47611a2a6eb369d42ff45eebbe96c80f8adc6d26` or step-644 `836bd8da4814f1f98b5add00676caecd91e76062b497d6163d7957fde58dfa38`.

Limitation: epoch count and the longer cosine schedule changed together. The eight-prompt screen is not the confirmation.

Implication: lower validation loss on this schedule did not select a new adapter.

### Expanded social and multitask training

Hypothesis: adding the remaining social posts, still with generic prompts, improves the reference.

Method: `EXP-20261117-005` trained a fresh rank-16 adapter for 338 steps. `EXP-20261116-003` is a separate topic-conditioned expansion.

Outcome: full-coverage October style +0.245 [+0.188, +0.305] versus checkpoint 250, perspective +0.246 [+0.117, +0.389]. Hash `6d74366c3f694fe0612277bb32f9af74e7aa46892043ee763684be030c9e461f`. The topic expansion was +0.034 [+0.008, +0.060], hash `ebea03073c08af1ff691ff8f10f72da3187fa331e6b514f5727d181592ce7585`. LinkedIn carried much of the movement. No demonstrated improvement over checkpoint 250.

Limitation: the social prompts were generic. A failure on this mixture does not show that topic-specific social training cannot help.

### Dense retrieval and adapter crossovers

Hypothesis: the train-only dense index helps checkpoint 250, or lets another adapter overtake it.

Method: `EXP-20261119-001` crossed checkpoint 250, seed 43, blog-only step 215, and the base model with retrieval off, frozen dense notes, and two frozen style excerpts. 312 drafts.

Outcome: retrieval-off checkpoint 250 was best. Dense notes made every adapter’s own style and perspective worse, and those within-adapter intervals excluded zero. Seed-43 weights matched `2ebfacc4cf1d9e679882db28b47b9f7223761b38f05bf3e70f16308d95f2a7fd`. No rejected adapter was promoted.

Implication: dense retrieval stays off by default. This tests one index and one note budget.

### Retrieval-conditioned SFT

Hypothesis: putting the same notes in the training prompt, with one arm meant to ignore copied note spans, removes the style penalty.

Method: `EXP-20261119-002`, two 60-step arms from checkpoint 250 on 960 visits.

Outcome: the planned 12-gram mask was not viable. After an 8-word overlap filter, 0 of 1,101,140 supervised tokens sat inside a shared 12-word span. Arm B minus Arm A under notes was style −0.138 [−0.287, −0.005], length-confounded, and the first-200-word interval included zero. Neither arm beat checkpoint 250 by 0.05 on the original prompt. Hashes beginning `0de09b39` and `7296bd6d` were not promoted.

Implication: this loss still supervised the full article. It does not test a target built only from note-supported facts.

### Prompt persona and format interventions

Hypothesis: a prompt change on the same adapter beats the one-line blog prompt.

Method: `EXP-20261120-001`. Compact persona, flexible format, style-habit prompt, and one-step revision. Exemplars were not generated. 40 development drafts.

Outcome: persona and flexible format were inconclusive and slightly worse on the October point estimate. Habit +0.101 [+0.026, +0.173] farther. Revision +0.768 [+0.042, +1.840] farther. The one-line prompt stayed the default.

Implication: these four arms do not replace the one-line prompt. A different persona text was not tested.

### Reverse-instruction SFT

Hypothesis: a frozen instruction that names topic, argument, audience, and structure beats a matched title-only continuation.

Method: `EXP-20261120-002`, two arms from checkpoint 250, both to step 115, both supervising 2,242,959 target tokens on 1,829 articles.

Outcome: the builder restated the title inside a task frame. It did not write a separate body argument. On 24 title-only topics, Arm B versus checkpoint 250 was style −0.013 [−0.103, +0.071]. Perspective was worse, +0.141 [+0.032, +0.256].

This is a failed title-derived reverse-instruction treatment. It is not a test of genuine content-derived reverse instructions, and guided generation was not run.

### StyleVector activation steering

Hypothesis: a contrastive activation vector on generated tokens moves style toward the author.

Method: `EXP-20261120-003`, Zhang et al., arXiv:2503.05213. 24 train articles attempted, 21 kept. Screening only. Confirmation was not run.

Outcome: the base model improved at layer 23, α 1.0, style −0.406 [−0.662, −0.148], and the steered mean 1.404 was still far from checkpoint 250’s 0.626. Checkpoint 250’s best estimate was layer 23, α 0.5, −0.027 [−0.142, +0.081]. Layer 15, α 1.0 was worse, +0.194 [+0.079, +0.307].

Implication: StyleVector moved the base model and did not show an incremental gain on checkpoint 250 large enough to confirm.

## Attempted but invalid, or measured and then dropped

- The 12-gram retrieval mask in `EXP-20261119-002` was measured and not trained.
- StyleVector confirmation was not run after screening failed the confirmation rule.
- Guided generation for the reverse-instruction arm was not run.
- Exemplar prompting in `EXP-20261120-001` was not generated.
- `EXP-20261117-006` trained on historical validation and test blogs and must not be scored on the frozen test.

## Data preparation blocked before training

### CharacterBot perspective pairs

`EXP-20261121-001` built 104 candidates. 43 passed automated filters. A 40-row read blocked the remaining 43: passages are verbatim, some questions are real conditional recommendations, and others do not answer the question or quote a guest. No optimizer step. No new style score. The block is about this candidate file.

### TinyStyler style-transfer pairs

`EXP-20261121-002` checked 12 verbatim windows and 4 local `llama3.2` rewrites. Extractive edits preserve meaning because they do not change the wording, so the style gap is 0. Zero of 4 rewrites preserved meaning. Recorded examples include blog:1012 missing the capitalized span “Master Your Product” (recall 0.944), blog:1303 dropping the qualification “not” (recall 0.136), blog:1551 dropping “never” (recall 0.708), and blog:1823 dropping the number “1” and the causal “if” (recall 0.250). No pair is `training_cleared`. TinyStyler was not trained.

## Proposed and not implemented

- A human-audited answer key for perspective supervision.
- Content-derived reverse instructions whose argument slot is an audited claim from the body.
- A cleared content-preserving style-transfer training file.
- Completing the LightRAG graph (10,269 documents still pending).
- Combining dense retrieval and LightRAG in one prompt.
- Production deployment, a video, and a course slide file. Those are deliverable gaps, not model results.

## What the completed experiments establish

On the existing October style and perspective evaluators, checkpoint 250 remains the best measured configuration among the adapters that were actually scored against it. Extra blog epochs, generic social expansion, dense notes, the title-frame reverse instruction, and StyleVector-on-checkpoint-250 did not clear the frozen improvement rule. The base model is farther away, and StyleVector can move the base model without catching checkpoint 250.
