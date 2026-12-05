# Training exposure options

No run was started. Checkpoint 250 stays the selected adapter. The token totals below are supervised target tokens from the EXP-007 ledger plus the Design A execution file. They match: admitted train complete documents sum to 2,610,748 supervised tokens (2,096,368 blog and 514,380 social).

Design A already spent 2,190,077 of those tokens in 164 steps. The unused admitted train remainder is 420,671 tokens: 14,795 blog, 37,246 LinkedIn, and 368,630 X.

## Option 1. One pass over every admitted train document

| Item | Value |
| --- | ---: |
| Unique blogs | 1,642 |
| Unique LinkedIn posts | 458 |
| Unique X posts | 8,741 |
| Visits | 10,841 |
| Repeated documents | 0 |
| Supervised tokens | 2,610,748 |
| Remainder when grouped by 16 | 9 |
| Runnable visits if the 9 shortest X rows are dropped | 10,832 |
| Optimizer steps | 677 |
| Warmup steps, `ceil(0.03 * 677)` | 21 |
| Cosine horizon | 677 steps, not the 250-step curve |

At Design A's measured 740 supervised tokens per second, the token total is about 59 minutes. The binding constraint is host RAM, not that estimate. Design A started near 14 GiB free and fell to 181 MiB by the last steps, while the GPU peaked at 11,281 MiB of 16,303. A 677-step run keeps the same long articles, so the GPU peak should be similar, and the RAM decline has longer to run. Do not launch unless available RAM is at least 8 GiB and no other GPU job is resident. Stop if RAM stays under 1 GiB. Do not lower the context length to make the run fit.

This option adds real unused documents and does not repeat an article. Its social instructions would still be the generic checkpoint-250 lines unless a topic label exists. That is a style expansion, not a topic-conditioned social set.

## Option 2. One blog pass, social posts only when a topic is accepted

Use the 1,640 admitted train blogs that remain after holding out `blog:2126` and `blog:2998` as session roundups. Add the 158 unused LinkedIn posts and any of the 8,047 unused X posts only after the labeler accepts a topic-only instruction. The 10 new blogs are 13,498 tokens. They do not by themselves justify a new fine-tune. The social addition is the diversity, and it is blocked on label quality. See `SOCIAL_TOPIC_LABELING_REVIEW.md`.

## Option 3. A second epoch of the blogs

A second visit to the 1,642 articles adds about 2.10 million supervised tokens and another long pass over the same documents. Design A already showed that a shorter complete-document run did not beat checkpoint 250. Repeating the long articles is the exposure Design B would have added, and it is not the default. More epochs are not assumed to help.

## Short posts

The proposed split would offer 3,043 style-accepted train visits only after it is adopted. Those tokens are not in the 2,610,748 figure. They are not part of option 1 or option 2.

## Openings and continuations

Leave them out. Complete articles already end on the author's last sentence and on an end-of-turn token. Openings put that token on an artificial cut. A later experiment could test them only if a measured completion failure remains after the production ceilings, and it would need its own registered run. It is not part of the next dataset.

## What the next file should be

Prepare option 2, and do not freeze the social rows until a fresh label sample no longer accepts promotions or reverses a stance. Option 1 can be trained without new labels, and it would mostly add generic-instruction X posts. That repeats the supervision Design A and checkpoint 250 already used, on a larger X sample. It is the wrong next experiment if the goal is better topic-conditioned author style.
