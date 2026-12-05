# Next SFT dataset proposal

No training run. Checkpoint 250 stays. Rejected and unreviewed topics are not given a generic instruction.

## What is exact

Ordinary admitted train blogs, excluding the two session roundups `blog:2126` and `blog:2998`:

| Piece | Documents | Supervised tokens |
| --- | ---: | ---: |
| Ordinary blogs | 1,640 | 2,095,071 |
| Verified LinkedIn topics | 0 frozen | 0 |
| Verified X topics | 0 frozen | 0 |

Social counts stay at zero until someone signs off on verifier accepts. The fresh file is an audit sample, not a training file.

## If the 250-row human review is done

Assume 135 LinkedIn posts kept and 85 X posts kept, near the 90% keep rate above. LinkedIn argument tokens in the class census average about 242 supervised tokens. X argument tokens average about 116. That is roughly 33,000 LinkedIn tokens and 10,000 X tokens, about 43,000 social tokens beside the blogs.

|  | Documents | Supervised tokens | Share of tokens |
| --- | ---: | ---: | ---: |
| Blogs | 1,640 | 2,095,071 | 98% |
| LinkedIn | 135 | ~33,000 | 1.5% |
| X | 85 | ~10,000 | 0.5% |
| Total | 1,860 | ~2,140,000 | 100% |

1,860 is not divisible by 16. The remainder is 4 (1,860 = 116 × 16 + 4). Do not drop four posts to force 116 steps. Warmup if a later run uses 116 steps would be `ceil(0.03 × 116)` = 4. Those step numbers are illustrative. They are not a schedule to launch.

Short X posts are not added in bulk. This sample accepted office jokes, a jeans aside, and a travel complaint. Those are authentic and low value for author fidelity. More short visits are not assumed to help.

## Against checkpoint 250 and Design A

| Run | Supervised tokens | Steps | Social labels |
| --- | ---: | ---: | --- |
| Checkpoint 250 | 2,986,457 | 250 | Generic short-post instructions, plus openings and continuations |
| Design A | 2,190,077 | 164 | Complete documents only. Did not beat checkpoint 250 on style. |
| This file, blogs only | 2,095,071 | not launched | None |
| This file plus a reviewed social batch | ~2,140,000 | not launched | Only human-kept topics |

The reviewed batch does not approach checkpoint 250's token count. It changes the social supervision from a generic line to a checked topic, on a few hundred posts. That is the point of the batch. It is not a reason to start training from this directory.

Host RAM is still the constraint. Design A fell to 181 MiB free near the end while the GPU peaked at 11,281 MiB of 16,303. A later launch needs at least 8 GiB free at the start, no other model on the GPU, context left at 16,384, and a stop if free RAM stays under 1 GiB.
