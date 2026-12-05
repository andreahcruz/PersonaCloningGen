# Optimization-intensity protocol

This campaign authorizes three production runs: one 128-pair run at learning rate 5e-7, then one full blog-corpus run, then one checkpoint-250 multitask run. No learning-rate sweep follows the first run. Checkpoint 250 stays selected. The candidate lock is unchanged. Its checkpoint hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` matches the file on disk. The 1e-3 gradient test and the 0.01 relative-L2 gate stay failed.

## What the 5e-6 run actually did

The loss stored in `EXP-20261127-005-dpo-scale-128` is the pre-update loss. It is computed from no-gradient log probabilities before backward and before `optimizer.step`. Step 6's pre-update loss was 0.000019 and its margin was 10.87. The gradient norm on that step was 0.010. The first five steps had mean gradient norm 31.0 and moved adapter L1 from 209 to 713.

Steps 7 through 32 had mean loss 0 and mean gradient norm 0.0001, while adapter L1 still rose from 792 to 1,479. Steps 33 through 256 added only 65 L1. At the step-32 Adam state, the first-moment vector had L2 norm 0.017 and RMS 2.7e-6. Objective saturation at step 6 is real. Parameter updates did not stop there. Adam momentum carried most of the remaining movement through step 32, and movement then slowed.

At step 32, the 96 pairs not yet visited had mean chosen delta -12.4 and rejected delta -270.2. The 32 visited pairs were -7.4 and -290.1. The probability change had already generalized to unseen pairs. That is not evidence that the weights were frozen after step 6.

## Experiment A

Same frozen 128 pairs, same two-pass order, same beta 0.1, same ceiling 5,137, same one-pair batch, same LoRA, dropout 0, sequence-summed DPO. The only change is the constant learning rate, from 5e-6 to 5e-7. Checkpoints at steps 6, 12, 32, 64, 128, 192, and 256. Development scoring uses steps 128 and 256 only.

## Recipe rule, fixed before Experiment A scoring

Lower style and perspective scores are closer to the author. A material generation degradation is a step-256 mean paired difference of +0.05 or higher versus the 5e-6 128-pair adapter on full-article style or on perspective.

Use 5e-7 for the two corpus runs if that degradation is absent and the pre-update loss stays at or above 0.001 past step 32. Use 5e-6 if step 256 shows that degradation, or if 5e-7 produces a non-finite gradient. If the generation differences are inside ±0.05 and the lower rate still saturates by step 32, keep 5e-6 and record that the tenfold reduction did not change the saturation point. Do not run another learning rate.
