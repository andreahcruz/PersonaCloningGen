# Expanded SFT proposal

No training run is proposed for execution. Checkpoint 250 stays. October 2026 evaluation stays frozen. The social topic file is not frozen, because the fresh labels are not reliable enough.

## What can be specified exactly

The ordinary blog pool is the 1,642 admitted train blogs minus `blog:2126` and `blog:2998`.

| Piece | Documents | Supervised tokens |
| --- | ---: | ---: |
| Ordinary admitted train blogs | 1,640 | 2,095,071 |
| Accepted topic-conditioned LinkedIn | 0 frozen | 0 |
| Accepted topic-conditioned X | 0 frozen | 0 |

A blog-only file would be 1,640 visits. That is not divisible by 16: the remainder is 8, so a runnable file under the current batch of 16 would be 1,632 visits and 102 optimizer steps. Dropping eight unique articles only to hit that modulus is not recommended. Warmup for a 102-step cosine would be `ceil(0.03 * 102)` = 4 steps. This is less supervised text than Design A (2,190,077 tokens, 164 steps) and less than checkpoint 250 (2,986,457 tokens, 250 steps). It does not add the unused social writing. It should not be launched as the next author-fidelity run.

## What is deliberately not in the file

- The two session-roundup blogs.
- Validation and test families.
- Opening and continuation tasks. Complete posts already end on the author's last sentence and an end-of-turn token. A later experiment could test openings only if a measured completion failure remains after the production ceilings. That would be its own run.
- Synthetic angles, persona text, and retrieval inside the training instruction.
- The 7,806 topic-eligible social posts, until a labeler passes a fresh sample that was not used to write the labeler.
- All 6,148 short X observations by default. Even after clean labels, a large short-X epoch is a hypothesis, not the default. Short posts are a small share of the style signal and a large share of the visits.

## Comparison

| Run | Visits | Supervised tokens | Steps | Social supervision |
| --- | ---: | ---: | ---: | --- |
| Checkpoint 250 | 4,000 | 2,986,457 | 250 | Generic short-post instructions, plus openings and continuations |
| Design A | 2,624 | 2,190,077 | 164 | 300 LinkedIn and 694 X posts, original topics only, no new social labels |
| This proposal, blogs only | 1,640 | 2,095,071 | not runnable at batch 16 without dropping 8 | None |
| This proposal, blogs plus accepted social | not countable | not countable | not countable | Blocked on label quality |

Design A did not beat checkpoint 250. Adding only the ten previously unused blogs, 13,498 tokens, does not change that. The unused social mass is real and already train-owned. It is not trainable as topic-conditioned text until the labels are clean.
