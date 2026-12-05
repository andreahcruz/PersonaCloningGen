# Expanded independent evaluation

Registered before any reserved target text is opened for this campaign. The consumed 64-title panel stays excluded. DEC-046 is not changed by these comparison arms.

## Status of the prior protocol

`experiments/EXP-20261202-004-development-closeout/FINAL_INDEPENDENT_EVALUATION_PLAN.md` was prepared and not executed. No generation uses seeds 2987601–2987630, 2987701–2987730, or 2987801–2987830. WAVE-C-74 was proposed and is now the authorized evaluation. This file expands that protocol before the reserves are read.

## Frozen system

The production route stays:

- Pass 2 for conventional blogs and provisionally supported long-form tasks. Hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`.
- DPO step 735 for X and LinkedIn. Hash `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43`.
- Fine-tuning only. No supplemental context in the proposed route.
- Nothing in this evaluation is installed.

## Sample, frozen before generation

Blogs. Recompute the 2026-11-29 eligibility draw: Jason Lemkin byline pages, 250–12,000 words, not a known URL or title, MinHash Jaccard below 0.2 against the cleaned blogs and against each other, then `Random(29848)` on the sorted eligible URLs. The first 64 are the consumed panel and are not used. The remaining 376 are the reserve. `Random(2987600)` shuffles that reserve. Walk that order, skip a family only for an isolation failure recorded before generation, and take the first 30. Seeds `2987601`–`2987630` in that order. The prompt is `Write a blog post in the style of Jason Lemkin about: {title}`. The article body is not a generator input.

Social. The reserve is the October test split in `experiments/EXP-20261003-004-relabel-continuations/raw/split_assignments.jsonl`, joined to that experiment's dataset by source id. Validation rows are not the reserve. A row is eligible only when the existing topic taxonomy returns one label and the source id and duplicate family are absent from training rows, preference pairs, the development and confirmation topic file, the gold file, and the consumed 64-title panel. `Random(2987700)` shuffles eligible X rows and `Random(2987800)` shuffles eligible LinkedIn rows. Take the first 30 of each. Seeds `2987701`–`2987730` and `2987801`–`2987830`. The prompt names only the taxonomy label: `Write an X post in the style of Jason Lemkin about: {topic}` or the LinkedIn equivalent. It does not quote the post.

The first ten seeds in each block are the architecture subset. The sample is not revised after a draft is read.

## Arms

Main comparison, all 90 requests, no supplemental context. 270 generations.

| Arm | Generator |
| --- | --- |
| A | Pinned base instruction model |
| B | Pass 2 |
| C | DPO step 735 |

Priority 1 dense interaction, first ten requests in each medium, the same frozen dense note on every generator. 60 generations.

| Arm | Generator |
| --- | --- |
| D | Pass 2 plus that note |
| E | DPO step 735 plus that note |

Priority 2, same ten requests, base model only. 120 generations.

| Arm | Added component |
| --- | --- |
| F | Mapped persona profile and medium guidance |
| G | The same dense note |
| H | LightRAG query-copy note |
| I | PersonaRAG rewrite-and-rerank note |

Priority 3, routed adapter only: pass 2 for blogs, step 735 for X and LinkedIn. 90 generations.

| Arm | Added component |
| --- | --- |
| J | LightRAG query-copy note |
| K | Mapped persona profile and medium guidance |
| L | The existing compact stack: medium guidance, the stored style example, the dense note, and the LightRAG note |

Total 540. An arm that cannot retrieve its component is a missing cell with a reason. It is not replaced by another configuration.

## Context rules

Dense retrieval uses collection `lemkin_train_only`, embedding `nomic-embed-text` on CPU, and the first eligible 90-word excerpt. The same excerpt is stored once per request and reused for arms D, E, and G. Retrieval excludes the target family and the development and confirmation group ids.

PersonaRAG rewrites the query with the mapped profile and reranks by characteristic-word overlap. It is the implemented rewrite-and-rerank step, not the published agent loop.

LightRAG is a lookup in the stored query-copy catalog. It is not a live ontology. A miss stays missing.

Supplemental context is a system turn, matching the existing architecture generator. The user turn is only the instruction. The three no-context arms have no system turn. That difference is part of the architecture, not a silent change to the main comparison.

## Inference

`apply_chat_template` with `tokenize=True` and `add_generation_prompt=True`. One beginning-of-sequence token on the no-context arms. End ids 128009 and 128001. Do not add 128008. Temperature 0.7, top-p 0.9, repetition penalty 1.15, sampling on, natural end of sequence. Total capacity 4,096. New-token budget is 4,096 minus the rendered prompt. No character truncation. No double beginning-of-sequence path.

## Metrics

Evaluator `completion-assessment.v2`. Blog has no character cap, so blog platform compliance is not a gate. X is 280 characters. LinkedIn is 3,000. Joint success is finished, platform compliance where a cap exists, and a direct topic code. The partial-inclusive joint is reported separately. No combined quality score.

Topic codes: direct, partial, neighboring, unrelated, ambiguous. One development reading. Not an independent human rating and not the Qwen judge.

Coherence, registered before the drafts are read:

- coherent: the draft connects and finishes a thought
- partial: a readable stretch, then a break, a stub, or a repeated block
- incoherent: the draft contradicts itself or cannot be followed
- insufficient: below the completion floor

Perspective:

- compatible: the stance matches a repeated train-owned claim, or the draft takes no specific stance
- incompatible: the draft contradicts a repeated train-owned claim on the same subject
- indeterminate: no reliable author evidence, or the draft's stance cannot be checked

## Statistics

Primary family, one test per medium: routed adapter versus base, and routed adapter versus the other adapter, on joint success. Six tests. Report the paired discordant counts and a two-sided exact binomial test on those pairs. Bonferroni threshold 0.05/6. Also report Wilson intervals for each rate and a bootstrap interval for the paired style-distance difference.

Architecture arms on ten requests are descriptive. Report counts, denominators, and Wilson intervals. Do not treat a nonsignificant result as equivalence. Do not add tests after seeing the drafts.

## Retry

A generation that crashes or does not write a row may be repeated once with the same seed, prompt, context, and decoding. A finished row is never regenerated because the writing looks poor. An interrupted run resumes from the ledger.

## Isolation stop

If a target family is present in training, preference data, the retrieval index used for that request, or a style example, that request is not generated. The skip is recorded. Difficult drafts are not removed after they are generated.
