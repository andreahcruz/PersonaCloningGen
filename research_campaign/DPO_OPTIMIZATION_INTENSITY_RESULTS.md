# Optimization-intensity results

Experiment `EXP-20261127-006-dpo-lr-5e-7`. One run. The frozen 128 pairs and the previous two-pass order were reused. Learning rate 5e-7. Checkpoint 250 stayed the init and the reference, and its hash still matches the candidate lock. Step 256 hash `4a701cba0120e5a6c719347eef87e58d420bfd507adcc238e125e0a75f2648d0`. Training took 1,579 seconds. Peak device memory was 14,869 MiB. Shared memory stayed 0.

## Trajectory

The stored loss is pre-update. Step 6 pre-update loss was 0.386 and the post-update loss on that same pair was 0.284. The gradient norm before clipping was 129. The parameter update norm was 0.0019. Step 32 pre-update loss was 0.069, gradient norm 14.8, update norm 0.0017, adapter L1 278. The first pre-update loss below 0.001 was step 41. Pass 1 mean loss was 0.048. Pass 2 mean loss was 0.0001. Final L1 was 603, against 1,550 for the 5e-6 run.

At step 32 the 96 unvisited pairs already had rejected-sequence delta -47.7, close to the visited pairs at -51.4. By step 256 the panel mean was chosen -1.9 nats and rejected -139.5, against -12.1 and -288.4 for the 5e-6 run. The lower rate delayed saturation and produced a smaller rejected-side move. It did not stop Adam from applying updates after the loss became small. At step 256 the update norm was 0.00002 and the Adam first-moment L2 was 0.003.

## Generation, step 256 minus the 5e-6 128-pair adapter

| Metric | 5e-7 | 5e-6 | Difference |
| --- | ---: | ---: | --- |
| Full style | 0.601 | 0.590 | +0.011 [-0.026, +0.047] |
| First 200 words | | | -0.002 [-0.058, +0.055], n=22 |
| First 400 words | | | +0.007 [-0.041, +0.053], n=15 |
| Perspective | 0.466 | 0.517 | -0.051 [-0.165, +0.077] |
| Words | 958 | 782 | +176 [-17, +379] |
| Citations | 0.167 | 0.125 | +0.042 [-0.125, +0.208] |
| Source overlap | 0.083 | 0.083 | 0 |
| Sentence-final | 13/24 | 7/24 | +0.250 [0.000, +0.500] |
| Token cap | 7/24 | 8/24 | -0.042 [-0.250, +0.167] |

Style and perspective against the 5e-6 adapter include zero. Perspective's point estimate is 0.051 closer to the author. That is not a +0.05 deterioration. Against checkpoint 250, style is -0.058 [-0.189, +0.030] and perspective is -0.082 [-0.198, +0.047]. Both include zero. Against the original 896-token adapter, style is +0.009 [-0.080, +0.075] and perspective is +0.060 [-0.044, +0.167].

## Recipe

The predeclared rule selects 5e-7. The loss was still 0.069 at step 32, and step 256 did not deteriorate style or perspective by 0.05 against the 5e-6 adapter. `research_campaign/DPO_EXTENSIVE_TRAINING_RECIPE_LOCK.json` freezes that rate for the two corpus runs. No further learning-rate run is started.
