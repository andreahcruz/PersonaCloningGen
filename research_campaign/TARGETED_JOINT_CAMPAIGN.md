# Targeted joint campaign

This file records EXP-20261201-006. The run does not continue the EXP-20261201-005 adapters. DEC-042 keeps pass 2.

## Why the previous joint file is not reused as the trainer input

EXP-20261201-005 had 6,266 rows and a real authentic majority, but the loader gave every kind the same turn and the loss gave every example the same weight. The capability kinds were 24 lines each. At 1e-4, step 40 answered a blog prompt with the capability sentence. The 2e-5 probe was logged and not used. Topic labels were six closed-vocabulary keywords. Retrieval rows were never built. Counterfactual edits of authentic posts were not separated from those short frames.

The authentic posts in that file came from the same train split used here. The failure was the supervision schedule, not a lack of author text.

## Curriculum that is actually built

| Kind | Target | Prompt |
|---|---|---|
| Persona | Unchanged train post | Historical medium instruction, no system block |
| Guided | Same post | One medium-guidance block, voice and format only |
| Style example | Same post | Guidance plus a different-family excerpt, with an instruction not to copy it |
| Topic | Social post whose EXP-20261115-007 label was accepted unchanged | `about: {topic}`. Labels are not human-approved. A topic that repeats a phrase from the post is dropped |
| Realization | Unchanged post | Up to three dollar figures taken from that post. Labeled target-derived, not retrieval |
| Counterfactual | The same post with its single dollar figure replaced | The new figure is required. Capped at 48. Labeled as an edited post |
| Capability | Short synthetic answer | Extraction, entity binding, missing information, or a distractor. The prompt does not ask for a Lemkin blog. Capped by the builder |

Blogs, Dear SaaStr, Q&A, openings, continuations, X, and LinkedIn stay in the persona rows. A row that does not fit in 2,048 tokens is dropped, not cut. One fortieth of train groups are held out of fitting and a few of those blogs are kept for a validation loss. Frozen development and confirmation group ids are excluded. The 376 families, the 64-title panel, and the gold file are not read.

Each optimizer step is four examples: a long authentic post, a second authentic post that is usually long, a context row that is usually a realization, and a rotating short or rare row. Capability is one visit in eight steps. The pack step aborts if capability examples exceed 8 percent or long-form examples fall below 35 percent.

## What is not in the training prompts

Dense excerpts and LightRAG lines are not attached. A retrieved passage that the authentic post does not use would be the incompatible supervision this campaign is forbidden to manufacture. PersonaRAG is not a training source: the local file is a vocabulary rerank, and the paper's agent loop was not scored. No documented author-position field is injected. The May 2026 `persona_profile.json` mixes YouTube and is not used.

The optional components the model does see are the combined medium block, a different-family style excerpt, target-derived figures, and a small set of edited figures and record exercises.

## Training budget

Written in `experiments/EXP-20261201-006-targeted-joint/config/budget.json` before the run.

- Fresh LoRA on the pinned instruction model. Rank 16, alpha 32, dropout 0, seven modules, NF4, bf16.
- Sequence 2,048, because the 3,072 measurement in EXP-20261201-005 reserved about 18 GiB on a 16 GiB card.
- Loss is the mean over supervised tokens in the step, so a short record cannot match a blog's gradient.
- Optimizer is torch AdamW, weight decay 0.01, clip 0.3. Eight-bit Adam was the historical Trainer setting. This manual loop already ran with torch AdamW, and 2,048 tokens fit without it.
- Scheduler is a 3 percent warmup and a cosine down to 10 percent of the base rate, so the last checkpoints still move.
- Six-step probes at 1e-4 and 2e-5. Keep 1e-4 only if the Quince Harbor fact answer is at least 40 words and contains $11.2 million. Otherwise use 2e-5.
- Main run: 180 steps, checkpoints at 60, 120, and 180. One 60-step extension only if the fact gate passes and blog style improved by at least 0.05 from step 60 to step 180.
- Seed 29868. Direct chat-template tokenization. End-of-turn id 128009 is in the loss. Pass 2 scoring keeps the historical double-BOS path.
- Decoding stays 0.7 / 0.9 / 1.15 during checkpoint comparison.

## Development gates

Eleven fresh prompts. Companies and topics are not the Brindle Harbor, Ashwick Forge, or EXP-20261201-005 panel. Promotion needs at least 3 of 4 fact prompts correct, both fact blogs at least 80 words, blog style on three plain posts no more than 0.15 worse than pass 2, and the topic X post at or under 280 characters without hitting its ceiling. A plain blog under 120 words does not count as a style win. Nothing is promoted by the score script.

Architecture ablations of guidance and style examples run only if the fact gate passes and style is within 0.25 of pass 2. Dense and LightRAG ablations are not run unless that gate passes and a local index answers. DPO is not started unless the promotion fact and style gates pass and a remaining writing defect is named first.

## Dataset that was built

File hash `6cce97641c6808c1f6ebe7356e713ce607b59479d67adf369aea12e937cdc294`. 5,778 rows.

| Kind | Rows | Note |
|---|---:|---|
| Persona | 3,542 | 1,112 blogs, 158 Dear SaaStr, 21 Q&A, 775 openings, 504 continuations, 682 X, 290 LinkedIn |
| Guided | 702 | Same posts, guidance block on |
| Style example | 436 | Guidance plus a different-family excerpt |
| Realization | 950 | Dollar figures that include a unit (`million`, `billion`, `m`, or `b`). Bare `$2` fragments were rejected |
| Topic | 54 | 53 LinkedIn and 1 X. Verifier-accepted original labels, not human-approved. Revealing phrases were dropped |
| Counterfactual | 46 | One unit-bearing figure replaced. Old figure is absent from the target |
| Capability | 48 | Synthetic records. Not Lemkin blogs |

X and LinkedIn persona rows each use one historical placeholder instruction. Topic-conditioned X supervision is one row. That is a coverage limit, not a claim that X topics were trained broadly. 283 complete articles and 87 continuations were over 2,048 tokens and were dropped rather than truncated. 88 holdout-group rows were removed from fitting. 24 holdout blogs were saved for a validation loss.

## Results

Training finished. No checkpoint is promoted. Pass 2 remains the operational adapter. Its directory hash after evaluation was still `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`.

### What was measured

One draft per prompt. Decoding stayed at 0.7 / 0.9 / 1.15. The new adapters used direct chat-template tokenization. Pass 2 used the historical double-BOS path. Blog ceilings were 768 tokens for plain posts and 512 for fact posts. Style is the train-owned blog distance. Lower is closer. A plain blog under 120 words was left out of the mean. The Qwen judge was not used.

| Adapter | Plain-blog style | Fact checks passed | Topic X |
|---|---:|---:|---|
| Pass 2 | 0.889 | 0 of 4 | 406 characters, ceiling, the word "outbound" is absent |
| Base, two prompts only | 1.748 on the one plain blog | 1 of 1 fact blog scored | not run |
| Joint step 60 | 0.746 | 0 of 4 | 471 characters, ceiling, says outbound |
| Joint step 120 | 0.619 | 0 of 4 | 447 characters, ceiling, says outbound |
| Joint step 180 | 0.755 | 1 of 4 | 382 characters, ceiling, says outbound |

The one fact pass is step 180's Pewter Foundry blog. It contains `$9.4M` and `28` customers. It also invents a sleep app, two founders, a `$99` price, and a `34%` growth rate, and it hits the 512-token ceiling. The string gate counts the required numbers. It does not treat that draft as grounded.

Step 180's three-metric answer is substantively right and fails the exact string `June 2024` because it writes `June '24`. The counterfactual blog never states `$16.8 million`. The X fact post never states `$9.4`. The distractor draft states Rowan Keel's `$9.4M` and does not attach the `3.2%` churn to that company. It then invents customers, growth, and a multi-billion-dollar profile for Lark Station. The missing-count draft says the customer count was not provided and also invents a profit margin and a marketing ratio.

The base fact blog states `$9.4 million` and `28` customers, finishes inside the ceiling, and reads as a generic company note. Pass 2's fact blog says `$9m` and `28` customers, with invented retention rates, and hits the ceiling.

Plain blogs at step 120 are in the author's register: second person, numbered asides, a direct hiring answer. Two of the three hit 768 tokens. Pass 2 finishes the recruiter blog at 218 tokens. The style gap is a real movement on this panel and it is not a completed-article comparison.

LinkedIn at step 60 finishes under the ceiling and discusses a founder who is still the top sales rep. The required word `salesperson` is absent. That is a proxy miss on a relevant draft.

### Why the later stages were not run

The extension required a fact-gate pass and a style improvement of at least 0.05 from step 60 to step 180. Style moved from 0.746 to 0.755. The fact gate failed. The extension was not trained.

DPO required the promotion fact and style gates. The fact gate failed, and the drafts that contain the right numbers also invent other numbers. DPO was not started.

The architecture ablation required the fact gate and style within 0.25 of pass 2. Style is within that band. The fact gate failed, so guidance, style-example, dense, and LightRAG arms were not generated. Historical pass-2 and checkpoint-250 retrieval results stay in the evidence note. They are not a new measurement of this adapter.

### Cost

The 180 optimizer steps took 1,110 seconds. Nvidia-smi, sampled during each step, peaked at 15,927 MiB of 16,303 MiB, and the shared-memory remainder stayed 0. PyTorch's reserved counter peaked at 30,492 MiB. Those two readings disagree. The run did not stop, because the stop rule uses the sampled shared remainder. Holdout loss was 2.347 at step 60, 2.299 at step 120, and 2.285 at step 180. The panel's 46 drafts took 1,679 seconds of generation.

Adapter directory hashes: step 60 `c70d13d8ac5083dd37630da90dd511e647a63b28c0b4d0d037db244be9952433`, step 120 `8a5b02ccbba5a537e8d8c7259361ae4db380835c82989fe0fffeced8f1141b64`, step 180 `1cb22bccd5956c4fa87a15c0968025965b2b4b9fce5954ec0e0ce345005e6c02`.

## Answers

1. Recovered evidence is the 30-topic October panel, the pass-2 selection deltas, the three-title medium panel, DEC-040, and DEC-041. PersonaRAG has no scored agent loop here. Dense retrieval on checkpoint 250 moved style farther from the author. Those numbers were not treated as interchangeable.
2. The training file has 5,778 rows. Authentic posts are the bulk. Realization rows require a unit-bearing dollar figure. Capability rows are 48. The 180-step schedule puts capability at 3.1 percent of examples and 0.1 percent of supervised tokens.
3. Prompts contain the historical instruction, and on a subset a medium-guidance block, a different-family style excerpt, target-derived figures, or an edited figure. Dense text, LightRAG lines, and author-belief notes were not included.
4. The adapter writes blog-length and LinkedIn-length drafts in the author's register on this panel. X drafts stay over 280 characters and hit the token ceiling.
5. Step 120's plain-blog style mean is 0.619 against pass 2 at 0.889 on the same three prompts. Most of those joint drafts are cut at 768 tokens.
6. The recruiter blog at step 120 is coherent until the ceiling. Pass 2 finishes a shorter version of that prompt. This panel does not show a general gain in completeness.
7. Step 180 can repeat supplied ARR and customer count, and it also adds figures that were not supplied. The counterfactual number is dropped. Topic X mentions outbound and runs long. Required-context behavior is partial.
8. The combined profile was in training and was not ablated at inference. No measured gain is claimed for it.
9. Style examples were a minority of training rows. Dense retrieval and LightRAG were not retrained or regenerated. No new benefit is claimed for them.
10. DPO was not justified. The fact gate failed, and several fact-bearing drafts invent other numbers.
11. Pass 2 remains the persona model for ordinary blogs, X, and LinkedIn. The base model remains the one that stated both Pewter Foundry figures and finished. No joint checkpoint replaces either role.
12. One fresh adapter was trained for every medium. It is not sufficient. Separate medium adapters were not trained, because this run does not show interference that a second adapter would fix.
13. Training steps took 1,110 seconds. The development panel took 1,679 seconds. Peak sampled GPU use was 15,927 MiB. Peak PyTorch reserved memory was 30,492 MiB.
14. One draft per cell, truncated blogs, one X topic row in training, no retrieval supervision, and a string gate that misses invented facts.
15. Before a final evaluation, freeze a generator that keeps supplied figures, declines missing ones, and finishes an X post under 280 characters, then hold the reserved sets until that freeze. Pass 2 stays in the application until that evidence exists.

