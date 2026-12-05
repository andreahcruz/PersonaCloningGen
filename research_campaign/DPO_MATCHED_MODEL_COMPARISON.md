# Matched DPO comparisons

All figures below are stored paired differences on the 24 development titles, seed 298, under the locked contract: temperature 0.7, top-p 0.9, repetition penalty 1.15, 2008 new tokens. Lower style and perspective scores are closer to the reference. An interval that includes zero is an unresolved difference, not evidence that the arms are equivalent.

October Relabeled SFT was not scored as its own arm on this contract. That comparison is unavailable. Checkpoint 250 is the extensive SFT checkpoint, not a substitute for that missing arm.

## Full-document DPO

Step 24 minus checkpoint 250: style -0.048 [-0.171, +0.035], perspective -0.062 [-0.179, +0.062], words +19 [-240, +288]. None of these intervals excludes zero.

Step 24 minus the original 896-token DPO adapter: style +0.019 [-0.061, +0.077], perspective +0.079 [-0.018, +0.174], words -56 [-224, +133]. Unresolved. The perspective point estimate favors the original adapter.

Step 24 minus the matched optimized 896-token arm: style +0.031 [-0.004, +0.066], perspective +0.042 [-0.048, +0.134], words -159 [-318, -8]. The only interval that excludes zero is word count. Style and perspective are unresolved.

## Optimized short context and the replay

Optimized 896 step 24 minus checkpoint 250: style -0.080 [-0.202, +0.002], perspective -0.104 [-0.183, -0.031]. Perspective excludes zero. Style does not.

Optimized 896 step 24 minus the eager replay: style +0.003 [-0.033, +0.039], perspective -0.002 [-0.089, +0.086]. Unresolved. A direct full-document-versus-replay contrast was not stored.

## Original DPO

Original DPO minus checkpoint 250, from the direct-DPO phase on the same contract: style -0.067 [-0.121, -0.023], perspective -0.142 [-0.225, -0.058]. Both exclude zero and favor the original adapter. This is the confirmed full-article style improvement. It is a development-panel result, not a promotion.

## Length-normalized DPO

Step 24 minus full-document step 24: style -0.021 [-0.055, +0.015], perspective -0.043 [-0.133, +0.043]. Unresolved.

Step 24 minus checkpoint 250: style -0.069 [-0.197, +0.018], perspective -0.106 [-0.200, -0.011]. Perspective excludes zero. Style does not.

Step 24 minus original DPO: style -0.002 [-0.087, +0.061], perspective +0.036 [-0.050, +0.126]. Unresolved.

Step 24 minus unmodified Llama: style -1.220 [-1.320, -1.126], perspective -0.280 [-0.415, -0.151].

A stored length-normalized-versus-optimized-896 contrast is unavailable.

## Direct DPO from unmodified Llama

Direct step 24 minus the base model: style -0.083 [-0.221, +0.052], perspective -0.081 [-0.189, +0.024]. Unresolved.

Direct step 24 minus checkpoint 250: style +1.067 [+0.888, +1.225]. That interval excludes zero and favors checkpoint 250.
