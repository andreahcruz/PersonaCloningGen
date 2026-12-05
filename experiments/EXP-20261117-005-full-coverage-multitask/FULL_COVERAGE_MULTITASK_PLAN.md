# Frozen sampling rule

This rule is fixed before the visit file is built. Exact counts are written by `config/build_plan.py` only after all 6,152 new label rows exist. Training does not start until that file says the readiness gate passed.

The loss used for checkpoint 250 is a token mean across each 16-example window, not a mean of 16 example losses. A short post therefore does not get the same gradient as a full article. Visit counts and token counts answer different questions. Ten thousand short visits are not ten thousand article visits.

The inherited block is the checkpoint-250 training order with the six session-roundup visits removed. Openings, continuations, and complete articles stay in that order, each source still capped at one inherited visit per task. If that block is not a multiple of 16, a few already-included complete articles are repeated so the next window starts on a boundary.

Each added window is one of those complete articles plus up to 15 newly accepted social posts that were not in the inherited short-post set. Posts are taken in source-id order, once. They are not copied to match blog token mass. The last window may be short. The step count is one pass over this file, with warmup equal to `ceil(0.03 * steps)`, cosine decay, and peak learning rate `1e-4`. No second epoch is added to fill the GPU.

The readiness gate requires at least 1,000 distinct added social sources, and at least 1,500 inherited complete articles, 700 openings, and 500 continuations. If the accepted labels miss that, the manifest is still written and training stops.

What this cannot separate: the added posts change the source count, the token total, the step count, and the scheduler length together. The inherited blog mixture is the part held closest to checkpoint 250.

## Frozen counts

Built after all 6,152 new label rows existed. Accepted new labels were 1,144 original and 281 one-correction. Of those, 1,319 are distinct posts that were not already in the checkpoint-250 short-post visits. 4,104 stayed unresolved and 623 were rejected.

The visit file has 5,407 rows and 3,149,952 supervised tokens. Optimizer steps are 338, with 11 warmup steps. Task visits: 1,691 complete articles, 799 openings, 598 continuations, and 2,319 short posts. Token shares are 95.2 percent blog, 2.4 percent X, and 2.4 percent LinkedIn. Distinct sources: 3,946. The longest source appears five times, which is a complete article plus its opening and continuation plus anchor repeats. Sixteen validation blogs are held out of the training file. Readiness passed.
