# Pass-3 resume integrity

Date 2026-11-29. No new training was run. Checkpoint 250 stays selected. The multitask slot stays pass 2.

## Full-blog history

`EXP-20261127-007-dpo-full-blog` trained 1,577 pairs, hash `10e0fe581cd0e97bd6aa74323240063f3ba2336a44bc053905faa6109e2977fd`, at learning rate 5e-7 and beta 0.1. The order seeds were `Random(2981577)` and `Random(2981578)`. The step log runs from 1 to 3,154 with no gaps. Each pass contains 1,577 unique pair ids and no duplicate ids. Pass 1 adapter `ad9d4bca1c2894d739084be151dcda10c164742394c555ac9999538a6da4ca95`. Pass 2 adapter `957016262fdfa23ca250db02f650dea45c0e7d93edc91e9b0763654e782b96a4`.

The trainer can resume from a checkpoint, but the final identity clock is 13,853.2 seconds against 10,340.4 seconds of recorded step time. That clock starts after the model load in the process that wrote the final identity. It is too long to be only the second pass. Both complete passes were executed in that process. The intermediate checkpoints are saves, not evidence of a restart.

Stored development means, lower closer: pass 1 style 0.5829, perspective 0.4342, 869.4 words, token cap 3/24. Pass 2 style 0.5850, perspective 0.5405, 822.4 words, token cap 5/24. Pass 1 minus checkpoint 250: style −0.076 [−0.194, +0.005], perspective −0.115 [−0.212, −0.024]. Pass 2 minus pass 1: style +0.002 [−0.043, +0.051], perspective +0.106 [+0.026, +0.203]. The second blog pass gave back the perspective gain. That happened inside one process, so it is not a resume artifact.

## What the multitask files confirm

Pass 3 loaded `experiments/EXP-20261128-001-dpo-cp250-multitask/raw/multitask/step_8000`. The source wrapper step is 8,000. All 448 Adam first-moment and second-moment slots have step counter 8,000. There is one parameter group: learning rate 5e-7, betas 0.9 and 0.999, epsilon 1e-8, weight decay 0.01, AMSGrad off. The same group is present at steps 9,000 and 12,000.

The step-9,000 checkpoint, saved after 1,000 continuation updates, has Adam step 9,000 on every slot. Step 12,000 has Adam step 12,000 on every slot. `train_extend.py` calls `load_state_dict` and does not write those counters itself. A silently new optimizer would have saved step 1,000 at the first continuation checkpoint. That did not happen.

The second-moment L2 is 2.379e-6 at step 8,000, 8.754e-7 at step 9,000, and 4.432e-8 at step 12,000. The 1,000-step ratio is 0.368. The pure decay `0.999^1000` is 0.368. The 4,000-step ratio is 0.0186, against `0.999^4000` of 0.0183. The second-moment direction is also preserved: median cosine from step 8,000 to 9,000 is 1.000, minimum 0.9997, with no shape mismatches across 448 tensors and 41,943,040 elements. This is the saved state continuing and then decaying, not a zeroed second moment.

The first-moment cosine over those same 1,000 steps has median −0.040, and every tensor is below 0.99. That does not show a bad restore. With beta 0.9, `0.9^1000` removes the step-8,000 first moment. The first-moment L2 moves from 4.38e-5 to 2.16e-4 and then to 8.64e-5, so some new first-moment signal appears during the pass. The first 50 pass-3 updates average 1.43e-6, smaller than the last 50 pass-2 updates at 7.57e-6. There is no large update spike at the resume boundary.

Adapter keys match between steps 8,000 and 9,000. The L1 change over those 1,000 steps is 24.23. The pass-3 log reports L1 of 105.27 from the post-load clone by step 12,000.

## What cannot be verified after the fact

The source checkpoint does not contain a random-number state. Dropout is 0, and the trainer does not sample, so that missing state does not change the DPO update. Generation still uses the topic seeds.

There is no scheduler state. The recipe is a constant learning rate.

The optimizer file does not name parameters. The continuation uses the same `load()` construction and then `load_state_dict`. All 448 slots kept matching shapes. That supports the same parameter order. It is not a named-parameter checksum.

No uninterrupted process trained steps 8,001 through 12,000. The step counters and second-moment decay show that the reloaded Adam state was not zeroed. They do not prove bit-level equality with a process that never exited. A separate equivalence diagnostic is not warranted for detecting a silent reinitialization. It would also not isolate the cause of the style and perspective change.

Pass 3 is not a confounded result of a failed optimizer restore.
