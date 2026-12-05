# Research results summary

Checkpoint 250 remains the selected research adapter. That selection is the result of the comparisons below. It is not a claim that the adapter is optimal in general, and a result of “no demonstrated improvement” is not a claim that the method cannot work under a different dataset, prompt, or budget.

Adapter hash: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. The untouched 16+16 blog test was not used in these runs.

## Original checkpoint-250 QLoRA

Question: can a multitask QLoRA continuation on train-only Lemkin text produce a usable author-style generator?

Method: QLoRA on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, rank 16, 250 optimizer steps, 16 examples per step. The executed file is the first 4,000 rows of `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl`.

Dataset: 1,600 complete articles, 800 openings, 600 continuations, 300 LinkedIn posts, and 700 X posts. All rows are split train. Supervised tokens: 2,986,457. Social instructions are two generic strings.

Execution: completed in `continuations/segment-006`. Validation loss at step 250 is 2.704.

Result: this adapter became the reference for later comparisons. The later runs did not replace it. Improvement over the base model was demonstrated in the retrieval-off October comparison in `EXP-20261119-001` (base-model style was about +1.14 farther, and that screening interval excluded zero). The training mixture itself was not a controlled contrast against a blog-only file of the same length.

Limitation: social visits use generic prompts, 1,096 documents repeat across task families, and 350 complete articles do not end on a sentence.

Genuinely tested: the 250-step multitask schedule was trained and scored. It was not a full-corpus or format-balanced training run.

## Additional blog-only training

Question: does more title-to-article training on the admitted blogs move October style past checkpoint 250?

Method: `EXP-20261118-001` continued from checkpoint 250 on 1,829 train-owned blogs. Evaluated steps 50, 100, 150, 200, and 215. The frozen 0.05 improvement rule was unchanged.

Dataset: 3,430 visit rows, SHA-256 `83f55df4c82623a7ffe422fcbd68a35bc295d6fcf42101558f1ab4950776718a`. Training loss moved from 2.318 in the first 50 steps to 2.025 over steps 151–215.

Execution: completed. The frozen blog test was not run.

Result: step 215 was the closest and still failed the 0.05 rule. Its intervals include no difference. Dear SaaStr source copying rose. No demonstrated improvement. Hash `2f1fa7001d63e3a13affcc1150201572a04209c2a2feaa48cd0dd9d6b8869702` was not promoted.

Limitation: this is one schedule and one blog file. It does not test a different objective.

Genuinely tested: the continuation ran and was scored. It was not an approximation.

## Expanded multitask training

Question: does adding the remaining social posts, still with generic prompts, improve the reference?

Method: `EXP-20261117-005` trained a fresh rank-16 adapter for 338 steps. The file kept the checkpoint-250 visit order and added 1,319 new social posts. An earlier topic-conditioned expansion, `EXP-20261116-003`, is a separate measured run and is not this file.

Dataset: the expanded social mixture. Validation loss on 16 blogs was 2.68. The `EXP-20261116-003` adapter hash is `ebea03073c08af1ff691ff8f10f72da3187fa331e6b514f5727d181592ce7585`. The full-coverage hash is `6d74366c3f694fe0612277bb32f9af74e7aa46892043ee763684be030c9e461f`.

Execution: both runs finished after host-RAM stops and resumes.

Result: full-coverage October style was +0.245 [+0.188, +0.305] versus checkpoint 250, and perspective +0.246 [+0.117, +0.389]. LinkedIn and X account for most of that movement. The earlier topic expansion was +0.034 [+0.008, +0.060], also carried by LinkedIn, while its fixed-length style interval included zero. No demonstrated improvement over checkpoint 250.

Limitation: the social prompts were still generic. A failure on this mixture does not show that topic-specific social training cannot help.

Genuinely tested: both adapters were trained and scored with the existing October evaluator.

## Dense retrieval crossovers

Question: does the train-only dense index help checkpoint 250 or let another adapter overtake it?

Method: `EXP-20261119-001` crossed checkpoint 250, seed 43, blog-only step 215, and the base model with retrieval off, frozen dense notes, and two frozen style excerpts. 312 drafts. The index is `lemkin_train_only`, the October v1 store.

Dataset: the existing development and confirmation topic sets. No new training file.

Execution: the planned matrix finished. Step 429, LightRAG, and the final blog test were not used.

Result: retrieval off, checkpoint 250 had the best mean October style (screening 0.692, confirmation 0.723). Dense notes made every adapter’s own style and perspective worse, and those within-adapter intervals excluded zero. No rejected adapter overtook checkpoint 250. Seed-43 weights matched `2ebfacc4cf1d9e679882db28b47b9f7223761b38f05bf3e70f16308d95f2a7fd`.

Limitation: this tests one index, one note budget, and one decoding setup. It does not show that every retrieval design spends style.

Genuinely tested: the crossover was generated and scored. It was not a prompt-only stand-in for retrieval.

## Retrieval-conditioned SFT

Question: if the same notes are in the training prompt, and one arm is meant to ignore copied note spans, does the adapter learn to use the notes without the style penalty?

Method: `EXP-20261119-002`, two 60-step arms from checkpoint 250 on the same 960 visits. The planned 12-gram mask was measured first and was not trained.

Dataset: 960 frozen visits. After an 8-word overlap filter, 0 of 1,101,140 supervised tokens sat inside a shared 12-word span. Before that filter there were 2,678 raw 12-gram hits. Of 842 visits with a money string or percentage, 486 had at least one of those strings in the four notes. The average share of those strings present in the notes was 16.1%.

Execution: both arms reached step 60. The mask was rejected before training.

Result: no demonstrated improvement. Arm B minus Arm A under the notes was −0.138 [−0.287, −0.005] on full-draft style, but the drafts were longer, the first-200-word interval included zero, and unmatched money was higher. Neither arm beat checkpoint 250 on the original prompt by 0.05. Hashes `0de09b39…` and `7296bd6d…` were not promoted.

Limitation: the loss still supervised the full article, so most of the target was not in the notes. This run does not test a target built only from note-supported facts.

Genuinely tested: the two continuations and the mask rejection were executed. The mask itself was not an approximation that was then trained. It was measured and dropped.

## Prompt-level style interventions

Question: can a prompt change, with the same adapter, beat the one-line blog prompt?

Method: `EXP-20261120-001` compared a compact persona, a flexible format block, a style-habit prompt, and one-step revision on development topics. Exemplar prompting was not generated. No training.

Dataset: 40 development drafts. The 30-topic gold file was not a generation input.

Execution: B, C, D, and F were generated. E was not.

Result: persona and flexible format were inconclusive and slightly worse on the October point estimate. The habit prompt was +0.101 [+0.026, +0.173] farther. Revision was +0.768 [+0.042, +1.840] farther, with two short off-title drafts. No demonstrated improvement. The one-line prompt stayed the default.

Limitation: one panel, one adapter, and no exemplar arm. A different persona text could still be tested.

Genuinely tested: the four generated arms. Exemplars were not tested.

## Reverse-instruction SFT

Question: does a frozen instruction that names topic, argument, audience, and structure beat a matched title-only continuation?

Method: `EXP-20261120-002`, two arms from checkpoint 250, both to step 115, both supervising 2,242,959 target tokens on the same 1,829 articles. Arm B used 242,169 prompt tokens and Arm A used 124,542.

Dataset: all 1,829 eligible train articles. The builder restated the title inside a task frame. It did not write a separate body argument. The contrast line is a flag on 1,742 articles.

Execution: both arms finished. Arm B resumed after host RAM fell under 1 GiB at steps 59 and 87. Guided generation was not run.

Result: no demonstrated improvement. On 24 title-only topics, Arm B versus checkpoint 250 was −0.013 [−0.103, +0.071] on style. Perspective was worse, +0.141 [+0.032, +0.256]. Arm B minus Arm A was −0.030 [−0.097, +0.039].

Limitation: the “argument” slot did not carry an audited argument, so this is a richer title frame, not a human-written brief.

Genuinely tested: the two training arms and the title-only development panel. Guided generation was not tested.

## StyleVector activation steering

Question: does a contrastive activation vector, added on generated tokens, move style toward the author?

Method: `EXP-20261120-003`, following Zhang et al., arXiv:2503.05213. The vector is the mean last-token difference between `title + authentic article` and `title + style-neutral answer`, at one layer, unnormalized. Neutral text came from the local base model. Alpha 0 reproduced 8 greedy tokens. Layers 15 and 23 and alphas 0.5 and 1.0 were screened.

Dataset: 24 train articles attempted, 21 kept after a 12-gram copy filter. Mean matched length 345.5 words, capped at 400. Five Dear SaaStr and sixteen conventional. Not human-approved.

Execution: screening was generated. Confirmation was not.

Result: the base model improved at layer 23, α 1.0, style −0.406 [−0.662, −0.148], and the steered mean 1.404 was still far from checkpoint 250’s 0.626. Checkpoint 250’s best estimate was layer 23, α 0.5, −0.027 [−0.142, +0.081]. Layer 15, α 1.0 was worse, +0.194 [+0.079, +0.307], and over-stylized the drafts. No configuration cleared the confirmation rule.

Limitation: 21 pairs, two layers, two strengths, screening n=12, and a local neutral writer.

Genuinely tested: the screened settings. This was not a prompt paraphrase of the paper. Confirmation was not run.

## Blocked perspective-supervision data

Question: can source-backed question-and-passage pairs supervise authorial perspective?

Method: `EXP-20261121-001` built candidates from train text and applied automated filters. A 40-row read followed. No optimizer step. CharLoRA was not implemented.

Dataset: 104 candidates. 43 passed the automated filters. 61 failed, 58.7 percent.

Execution: construction and inspection only. Training did not start.

Result: the inspection blocked the remaining 43. Passages are verbatim, and some questions are real conditional recommendations. Others do not answer the question or quote a guest. No style or perspective score exists, because there are no new drafts. No demonstrated improvement, and the method was not trained.

Limitation: the block is about this candidate file. It does not show that a human-audited answer key would fail.

Genuinely tested: the filter and the read. The training method was not tested.

## Blocked style-transfer data

Question: can a neutral source and an authentic target form a content-preserving pair?

Method: `EXP-20261121-002` took 12 verbatim windows from train-owned question-titled Dear SaaStr articles. One arm only stripped a leading discourse marker. Another asked `llama3.2:latest` at temperature 0 to rewrite 4 windows. TinyStyler was not trained.

Dataset: 12 train windows. Targets stayed verbatim. No pair has `training_cleared` or `human_approved`.

Execution: the 12 extractive edits and 4 rewrites were checked. No training file was written.

Result: all 12 extractive sources preserve meaning because they do not change the wording, so the style gap is 0. Zero of 4 rewrites preserved meaning. No demonstrated improvement, and no style-transfer model was trained.

Limitation: four local rewrites are a small sample of one model. A human restatement could still succeed. The failure does not show that content-preserving style transfer is impossible.

Genuinely tested: the pair-construction check. The training method was not tested.
