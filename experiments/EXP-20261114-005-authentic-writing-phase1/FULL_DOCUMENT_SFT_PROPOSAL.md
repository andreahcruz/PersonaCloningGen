# Full-document supervised training proposal

Revision 2026-11-14, after the exposure recount in `metrics/exposure_designs.json`. The stage-1 section below is the earlier 4,000-visit sketch. It is not the recommended run. The recount is the one to use.

Do not start either run until it is reviewed. Checkpoint 250 stays the comparison adapter. No dataset file from `EXP-20261111-010` or `EXP-20261111-007` is to be edited. A new run gets a new `experiments/EXP-*` directory and a new execution file. Context stays 16,384. No admitted blog, LinkedIn post, or X post required a longer window.

## Recount, 2026-11-14

Command: `host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261114-005-authentic-writing-phase1/config/exposure_designs.py`

Checkpoint 250’s 4,000 training visits are 2,630 distinct source documents and 2,481 group ids, 2,986,457 supervised tokens, 250 steps. The 1,600 complete articles are unique. The 30 blogs that appear only as an opening or a continuation are all in the admitted task pool, and their complete-article rows add 33,884 supervised tokens.

Two feasible complete-document designs use those same documents. Social instructions stay the generic lines checkpoint 250 trained on. Author text is unchanged. Neither design isolates auxiliary-task removal.

| | Checkpoint 250 | A, one pass | A, runnable | B, 4,000 visits |
|---|---:|---:|---:|---:|
| Blog visits | 1,600 complete + 800 opening + 600 continuation | 1,630 complete | 1,630 complete | 3,000 complete |
| X visits | 700 | 700 | 694 | 700 |
| LinkedIn visits | 300 | 300 | 300 | 300 |
| Training visits | 4,000 | 2,630 | 2,624 | 4,000 |
| Repeated documents | 822 twice, 274 three times | 0 | 0 | 1,370 articles twice |
| Unique source documents | 2,630 | 2,630 | 2,624 | 2,630 |
| Unique group ids | 2,481 | 2,481 | 2,475 | 2,481 |
| Blog supervised tokens | 2,047,689 complete; 830,179 auxiliary | 2,081,573 | 2,081,573 | 3,835,137 |
| X supervised tokens | 32,112 | 32,112 | 32,027 | 32,112 |
| LinkedIn supervised tokens | 76,477 | 76,477 | 76,477 | 76,477 |
| Total supervised tokens | 2,986,457 | 2,190,162 | 2,190,077 | 3,943,726 |
| Optimizer steps | 250 | 164, with 6 visits left over | 164 | 250 |

Design A is one visit to each of the 1,630 complete articles and the same 700 X and 300 LinkedIn rows. 2,630 is not divisible by the gradient accumulation of 16. The runnable version drops the six shortest X rows (`x:14086`, `x:17166`, `x:12367`, `x:16142`, `x:18240`, `x:19810`), 85 supervised tokens, so the loader has 164 full steps and every article remains. Those six group ids are the only coverage change.

Design B keeps 250 steps. It shuffles the 1,630 articles with seed 42 and walks that order until the visit count is 4,000. 1,370 articles are shown a second time and 260 once. The extra presentations are 1,753,564 supervised tokens. Net tokens versus checkpoint 250 are +957,269, because 830,179 auxiliary tokens come out and 1,787,448 complete-article tokens go in (the 33,884 restored blogs plus the 1,753,564 repeats). Social tokens do not change.

The cosine schedule on checkpoint 250 is base learning rate 1e-4, `warmup_steps` stored as 0.03. Eight warmup steps reproduce the logged rate at step 101, 6.7777e-5. The logged rate at step 250 is 4.21e-9. Design B uses that same 250-step horizon. Design A with the same warmup ratio finishes the cosine at step 164, so its learning-rate horizon is shorter even at the same base rate. Matching the 250-step learning-rate values onto 164 steps would be a third change and is not part of A.

Segment 006, steps 101–250, averaged 711.9 supervised tokens per second and 16.5 seconds per step. Peak GPU use in that segment was 15,623 MiB on the 16,303 MiB card, and peak reserved memory was 13.05 GiB. At that token rate, A is about 51 minutes and B is about 92 minutes. Both still have to load the longest article, so the memory class does not change and the context does not need to grow. These times are extrapolations from the second half of checkpoint 250, not a new profiled run.

What a result would mean:

- A style gain on A would be one pass over these complete documents at 164 steps, not proof that the auxiliary tasks were harmful. The lost 86 steps, the lost 796,380 tokens, and the shorter cosine are in the same comparison.
- A style loss on A would not prove the auxiliary tasks were necessary. The same confounds point the other way.
- A style gain on B would be the 4,000-visit complete-document mixture, including 1,370 second views of long articles. It would not isolate auxiliary-task removal.
- A style loss on B would not isolate it either. The extra 1.75 million article tokens can themselves move length and copying.
- An interval that contains zero is not evidence the new adapter matches checkpoint 250. Checkpoint 250 stays unless style and perspective move closer and the interval excludes zero in that direction.

Guardrails, unchanged from the October evaluator: task adherence, writing quality where `october-2026.v1` already reports it, completion under the frozen budgets and separately under the production ceilings, and copying. No new style metric. The fixed-length style diagnostic stays available for a matched comparison.

## Recommended next run

Design A, the runnable 164-step file. It is the informative next run because the priority is author fidelity without a new repetition load. B adds a second pass over 1,370 of the same long articles that already dominate the token mix. That is the exposure most likely to reinforce long blog outputs, and a gain could not be separated from it.

A still does not answer “did the openings and continuations cause the completion misses.” It answers a narrower question: whether one complete-document pass, at 164 cosine steps, is enough to hold or improve style against checkpoint 250. If the style interval excludes zero in the wrong direction, or a guardrail fails, checkpoint 250 stays. If the interval contains zero, checkpoint 250 also stays. Only a favorable interval that excludes zero, with the guardrails intact, would replace it.

Do not train this file until that reading is accepted. Do not combine it with new social topics, a new loss, or a longer context.

The proposal has two stages. Only the first is a controlled comparison. The second waits on the label audit.

## What is already true

Every admitted blog, LinkedIn post, and X post fits in 16,384 tokens with its instruction, the Llama 3.1 chat template, and the final end-of-turn token. The longest blog chat sequence is 13,494. There is no document-length reason to raise the training context or to keep splitting articles.

Checkpoint 250’s 4,000 training visits and 2,986,457 supervised tokens are:

| Task | Visits | Supervised tokens | Share of tokens |
|---|---:|---:|---:|
| Complete article | 1,600 | 2,047,689 | 68.6% |
| Continuation | 600 | 603,320 | 20.2% |
| Opening | 800 | 226,859 | 7.6% |
| Complete X | 700 | 32,112 | 1.1% |
| Complete LinkedIn | 300 | 76,477 | 2.6% |

The 1,600 articles are a long slice of the corpus (median about 725 words, versus 526 words for all eligible blogs). Openings place end-of-turn after a requested partial. Continuations place end-of-turn at the article’s last sentence, after a “continue” instruction. Complete articles already place end-of-turn at the real ending. X and LinkedIn instructions are generic. The label pilot can replace 54 of 100 X instructions and 81 of 100 LinkedIn instructions with a checked topic, and it is not good enough to relabel the pools blindly.

## Stage 1 — isolate the auxiliary tasks

Question: if the same complete documents are trained without opening and continuation targets, does author style hold and do completion or topic behavior change?

Hold fixed against checkpoint 250:

- Base model `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, revision recorded as `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`.
- Rank-16 QLoRA, token-mean loss, 250 steps, 16 examples per step, seed 42.
- The same 1,600 complete-article rows, the same 700 X rows, and the same 300 LinkedIn rows. Same instructions. Same author targets. Same group ids and the train split.
- Evaluator `october-2026.v1`. No new metric. Checkpoint 250’s stored answers stay the control on the frozen suite.
- Retrieval off for the style comparison.

Change only this:

- Remove the 800 openings and the 600 continuations.
- Add the complete-article row for the 30 blogs that currently appear only as an opening or a continuation, so those documents are not dropped.
- Fill the schedule back to 4,000 visits by cycling the complete-article pool with a fixed seed. Write the realized supervised-token total beside 2,986,457.

Expected confound: token mass rises. Auxiliary rows are 830,179 tokens. Complete articles average 1,280 supervised tokens, so filling 1,400 visits with articles adds on the order of 0.96 million tokens if the sample matches that mean. The extra tokens are more exposure to articles the run already contains, plus the 30 restored blogs. They are not a new task and not a new instruction. Report the realized total. Do not pretend the runs saw the same number of tokens.

A second, optional sensitivity pass can chase the same token total by mixing about 595 extra article visits, the 158 unused admitted training LinkedIn posts, and about 647 additional X posts. Those headcounts come from the measured means (1,280, 248, and 46 tokens) and will move once the real rows are summed. That pass confounds auxiliary removal with broader social coverage. It is not the primary comparison.

Do not, in stage 1:

- Change social instructions, including the 54 and 81 usable pilot labels.
- Add persona text, format checklists, or length quotas.
- Raise 16,384.
- Repeat near-duplicate X text on purpose. The eligible X file has 1,068 extra copies of a normalized post beyond the unique 18,892. The stage 1 social rows are the existing 700 and should not be expanded by those copies.
- Move a validation or test family into training. The 30 restored blogs must already be admitted training documents. If any is not, leave it out and record the gap.

## How to read stage 1

Primary: style and perspective distance versus checkpoint 250 on the frozen suite. The adapter is for author style and perspective.

Guardrails, set before the run and not used as a reason to fish for a better checkpoint:

- Task adherence does not fall by a margin whose paired interval excludes zero in the wrong direction.
- Copy failures stay at zero.
- Completion and cap rate are reported at the frozen budgets and, separately, at the production ceilings (blog 2,008, LinkedIn 551, X 91). A change that appears only at 768 is a budget effect.
- Writing quality is reported where `october-2026.v1` already reports it. It is not a new rubric.

Six-article slices have been too small to settle completion. The 30-topic panel is the comparison that can change the recommended adapter. If style holds and the guardrails hold, stage 1’s adapter becomes the supervised baseline. If style moves away, checkpoint 250 stays.

What stage 1 cannot answer: whether true social topics help, and whether seeing 8,741 X posts instead of 700 helps. Those are stage 2 and a later coverage run.

## Stage 2 — social instructions, after the label gate

Only if stage 1 is accepted, and only on a new adapter that starts from the same base rather than from a half-applied mixture.

Replace the generic X and LinkedIn instructions with the prompt contract, using a topic the audit marked training-suitable. Keep the author text byte-identical. Omit the angle unless the audit kept it. Abstain rows keep the old generic instruction or drop out of the topic arm. They do not get a guessed topic.

The first version of this stage should reuse the same 700 and 300 posts, restricted to posts whose labels passed the audit, so coverage does not change at the same time as the instruction. Posts without an accepted label stay on the stage 1 instruction. That leaves a partial relabel. Record how many of the 700 and 300 actually change. If that count is small, the stage is underpowered and should wait for a reviewed full label run.

The label prompt has to be revised and the same 200 posts relabeled before any full labeling. The required revisions are in `SOCIAL_LABEL_QUALITY_AUDIT.md`: abstain on links and pure promotions, no angle under 40 words, no copied statistics. Until that rerun agrees with the audit, stage 2 stays closed.

## What not to combine

| Factor | Isolated in | Confounded if combined with |
|---|---|---|
| Drop openings and continuations | Stage 1 | Stage 2 topics, extra X coverage, a new loss |
| Real social topics | Stage 2 | Auxiliary removal, if both are new in one adapter |
| More unique X posts | A later coverage run | Either stage, because X is 1.1% of tokens today and a large visit increase still adds little token mass under token-mean loss |
| Longer context | Not proposed | Document length does not require it |
| Preference pairs | After both stages | The October judge, if that judge’s score is used as the reward |

Token-mean loss is why article tokens dominate and why adding thousands of X posts would barely move the gradient. If a later coverage run wants short-form style to matter, it has to say so and change the visit mix or the loss on purpose. Square-root length loss already failed that test in `EXP-20261113-001` and is not part of this proposal.

## Selection

The eventual adapter is chosen for author style and perspective, with the guardrails above. Checkpoint 250 remains the default until a stage 1 result beats it on that rule. Historical budgets stay on the historical table. Production ceilings stay in `GENERATION_BUDGET_RECOMMENDATIONS.md` and are not written into the training prompt.
