# Checkpoint 250 seed reproduction

EXP-20261118-003 is a near-replication, not an exact reproduction. One fresh LoRA was trained for 250 steps on the original 4,000 visits. The original seed was 42. The new seed was 43. Checkpoint 250 was not the initialization and was not modified.

## Answers

1. The recipe was reconstructed from the executed file and segment-006, not exactly replayed. The original checkpoint is one resumed optimizer trajectory: segment-006 continued from segment-003 step 100 with the optimizer, scheduler, and RNG. This run started at step 0 on Unsloth 2026.5.2 and Transformers 5.5.0. Visit order, loss masking, rank, targets, batch, learning rate, weight decay 0.01, warmup 8, and the 250-step cosine are the original settings.

2. The executed training mixture is 1,600 complete blogs, 800 blog openings, 600 blog continuations, 300 LinkedIn posts, and 700 X posts. The last 16 rows of the execution file are validation and were excluded. Later notes that swap the social counts do not match this file.

3. Yes. Re-tokenization matched 2,986,457 supervised tokens with zero length mismatches. The resumed training slices also counted 2,986,457 supervised tokens. The frozen train hash is `56d939abd116783fdbac319d7f262180af84da4327684aaa4a5ca4656ceab6ee`.

4. The seed changed the fresh LoRA draw and whatever CUDA randomness the current kernels still have. It did not change dropout, because dropout is 0, and it did not change visit order, because the sampler is sequential. The data seed 3407 was recorded originally and did not shuffle that file.

5. Yes. Across 250 paired steps the mean loss gap is −0.0029 and the largest absolute gap is 0.010. Host RAM stopped the new run at steps 49, 116, 129, and 164. Each resume kept the optimizer state. Wall clock was 76.8 minutes.

6. On blogs, style is +0.065 [−0.044, 0.197] and perspective is +0.033 [−0.156, 0.234]. On LinkedIn, style is −0.100 [−0.212, 0.008] and perspective is −0.176 [−0.399, 0.059], with seed 43 about 94 words longer. On X, style is +0.082 [0.020, 0.144] and perspective is +0.120 [0.000, 0.234]. Pooled style is +0.015 [−0.046, 0.079] and pooled perspective is −0.008 [−0.119, 0.108]. Positive means seed 43 is farther from the author.

7. The pooled and blog gaps are inside the usual uncertainty. The X style and perspective gaps, and the LinkedIn length gap, exclude zero. Those social prompts are one generic instruction repeated at 16 seeds, so the intervals are narrower than a 16-topic comparison. A six-excerpt blind read with `qwen2.5:14b` split 3–3 and is only a diagnostic.

8. Checkpoint 250 does not look unusually favorable on blogs or on the pooled scores. It is closer on the shared X prompt. The loss curves do not show a lucky optimization path.

9. The recipe is stable enough to keep as the baseline. It is not shown to be optimal. Keep checkpoint 250. Do not promote `2ebfacc4cf1d9e679882db28b47b9f7223761b38f05bf3e70f16308d95f2a7fd`.

10. The separating experiment is one blog-only run at seed 43, using the already frozen train-only blog visits and the 215-step schedule from EXP-20261118-001. This study holds the mixture fixed and changes the seed. That run would hold the new seed fixed and change the mixture. Do not start it without authorization.

The reserved blog test sample was not generated. No second seed was trained.
