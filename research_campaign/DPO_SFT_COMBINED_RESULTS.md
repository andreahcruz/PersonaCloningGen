# Combined DPO plus SFT results

Experiment `EXP-20261127-004-dpo-sft-combined`. One training run. The matched control is the existing full-document sequence-summed adapter and was not retrained. Checkpoint 250 stays selected. No adapter is promoted. The Qwen judge was not used. This run does not compare the combined objective with a matched full-document SFT-only adapter, because that control was not authorized.

## Training

`lambda_sft` is 24.288, fixed at initialization so the summed weighted SFT gradient norm is 25 percent of the summed DPO gradient norm. Policy and reference are checkpoint 250. The original 12 authentic-versus-base pairs were trained at ceiling 5,137 with sequence-summed DPO plus a mean-token SFT term on the authentic chosen completion only. Step 24 hash `79a21308744280ac21ea1c0aae251bd81d15c75214429d69d2aee33deb247c23`. Checkpoint 250 and the full-document step-24 adapter were unchanged. Optimizer time was 138 seconds. Peak allocated memory was 9151 MiB. Device memory peaked at 13191 MiB. Shared memory stayed 0. Every gradient was finite. Final adapter L1 from initialization was 1355, against 1302 for the full-document control.

The DPO loss was 0.693 on the first pair and was numerically zero from step 13 onward. The SFT loss stayed near 2.0 to 2.3. Those losses are different scales and are not a single progress number. The 1e-3 absolute gradient test and the 0.01 relative-L2 gate remain failed.

## Generation, step 24 minus full-document step 24

This is the principal comparison. Lower style and perspective scores are closer to the reference. Paired intervals use seed 298 on the 24 development titles.

| Metric | Combined | Full-document | Difference |
| --- | ---: | ---: | --- |
| Full style | 0.688 | 0.611 | +0.077 [+0.027, +0.128] |
| First 200 words | 0.733 | 0.707 | +0.021 [-0.056, +0.104], n=21 |
| First 400 words | 0.633 | 0.639 | -0.003 [-0.103, +0.112], n=13 |
| Perspective | 0.497 | 0.486 | +0.010 [-0.101, +0.117] |
| Topic coverage | 0.826 | 0.794 | +0.032 [-0.043, +0.106] |
| Words | 754 | 879 | -125 [-349, +97] |
| Repetition | 0.0003 | 0.0003 | 0.000 [-0.001, +0.001] |
| Citations | 0.083 | 0.167 | -0.083 [-0.292, +0.125] |
| New digits | 12.8 | 18.4 | -5.6 [-11.0, -0.3] |
| Source 8-grams | 0.083 | 0.083 | 0 |
| Sentence-final | 14/24 | 9/24 | +0.208 [-0.083, +0.500] |
| Token cap | 3/24 | 5/24 | -0.083 [-0.292, +0.125] |
| End of turn | 21/24 | 19/24 | descriptive |

Full-article style moved away from the author. That interval excludes zero. First-200 style, first-400 style, and perspective include zero, so those comparisons are unresolved. Word count, citations, source overlap, repetition, sentence-final punctuation, and token-cap rate also include zero. New-digit count is lower, and that interval excludes zero. Sentence-final punctuation is descriptive. Substantive coherence remains unresolved.

Step 12 against full-document step 12 does not show the same style separation: style +0.019 [-0.041, +0.074], perspective -0.030 [-0.105, +0.045]. Word count is shorter, -255 [-463, -28]. New digits are lower, -7.5 [-13.1, -2.1]. Source-overlap difference is +0.125 with a lower bound of 0, so that contrast is unresolved.

## Other step-24 comparisons

Against the original 896-token DPO adapter, full style is +0.096 [+0.013, +0.172] and perspective is +0.090 [+0.005, +0.172]. Both intervals exclude zero and favor the original adapter. Words are -181 [-374, +3]. New digits are -4.9 [-9.4, -0.6].

Against checkpoint 250, full style is +0.029 [-0.093, +0.128] and perspective is -0.052 [-0.123, +0.006]. Both intervals include zero. The comparison is unresolved.

Against unmodified Llama, full style is -1.122 [-1.205, -1.042] and perspective is -0.226 [-0.350, -0.114]. Both intervals exclude zero and favor the combined adapter over the unmodified model. New digits are +7.6 [+3.8, +11.5].

Against length-normalized full-document DPO, full style is +0.098 [+0.042, +0.155], which excludes zero and favors the length-normalized adapter. Perspective is +0.054 [-0.041, +0.147] and includes zero. Words are -308 [-477, -144]. New digits are -9.7 [-16.7, -3.8].

## Interpretation

The supplementary SFT term increased chosen-sequence reinforcement and reduced rejected-sequence suppression relative to full-document DPO. On the development panel, that change coincided with a full-article style score farther from the author than the matched control. It did not establish a perspective change against that control. Stronger authentic-response reinforcement did not produce closer development drafts. Checkpoint 250 stays selected. No further training is authorized.
