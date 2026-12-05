# Training duration on the reused development panel

These contrasts are stored results. Lower is closer for style and perspective. An interval that contains zero is unresolved. Pass 2 is not a universal optimum. It is the better multitask endpoint on this panel, and the better blog endpoint on perspective, under the comparisons below.

Checkpoint 250 full style is 0.6590 and perspective is 0.5487.

## Full blog, one uninterrupted process

Pass 1, step 1,577, hash `ad9d4bca1c2894d739084be151dcda10c164742394c555ac9999538a6da4ca95`: style 0.5829, perspective 0.4342. Versus checkpoint 250, style −0.076 [−0.194, +0.005] includes zero, and perspective −0.115 [−0.212, −0.024] excludes zero.

Pass 2, step 3,154, hash `957016262fdfa23ca250db02f650dea45c0e7d93edc91e9b0763654e782b96a4`: style 0.5850, perspective 0.5405. Versus pass 1, style +0.002 [−0.043, +0.051] includes zero, and perspective +0.106 [+0.026, +0.203] excludes zero and is farther. Versus checkpoint 250, both primary intervals include zero.

The second pass reversed the perspective gain. Both passes ran in the process whose identity clock is 13,853 seconds, longer than the 10,340 seconds of recorded steps, so this reversal is not a resume artifact.

## Multitask continuation

Pass 1, step 4,000: style 0.5684, perspective 0.5299. Versus checkpoint 250, style −0.091 [−0.214, +0.001] and perspective −0.019 [−0.123, +0.087]. Both include zero.

Pass 2, step 8,000, hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`: style 0.5404, perspective 0.4486. Versus checkpoint 250, style −0.119 [−0.240, −0.037] excludes zero, and perspective −0.100 [−0.210, +0.011] includes zero. Versus pass 1, both primary intervals include zero.

Pass 3, step 12,000, hash `3d89ba07e755b9496f7abfa4939527a097c103a4f98afed9339b3c30173625de`: style 0.6074, perspective 0.5707. Versus pass 2, style +0.067 [+0.002, +0.131] and perspective +0.122 [+0.020, +0.223]. Both exclude zero and favor pass 2. Versus checkpoint 250, both include zero. The continuation rule failed. Passes 4 and 5 were not run.

Pass 3 restored the step-8,000 Adam state. The saved counters are 8,000, then 9,000, then 12,000. The pair hash stayed `57b3427ee926605fcfa65cd309657cc4c70ce6058abeb30502df059551101c6e`. The learning rate stayed 5e-7. Bit-level equality with a process that never exited was not tested. The random-number state was not stored. The 1e-3 gradient test and the 0.01 relative-L2 gate remain failed.

## What the reversals support

The development panel shows two duration reversals: full-blog pass 2 gave back perspective, and multitask pass 3 gave back both primary metrics. That is evidence of deterioration on this reused panel after an additional pass. It is not, by itself, proof of preference overoptimization, training overfitting, or task interference.

The logs are consistent with continued updates after the preference loss was already near zero, including further rejected-sequence suppression and AdamW weight decay of 0.01. They do not isolate those updates as the cause of the draft change. X-post gradients were smaller in pass 3 than in pass 2, so X-gradient dominance is not the explanation. The pass-3 order was a complete distinct shuffle, not a replay.
