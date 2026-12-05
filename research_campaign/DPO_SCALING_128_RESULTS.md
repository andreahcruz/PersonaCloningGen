# 128-pair standard DPO results

Experiment `EXP-20261127-005-dpo-scale-128`. One training run, 256 optimizer steps, two shuffled passes over 128 unique pairs. The matched control is the existing 12-pair full-document adapter at step 24. Checkpoint 250 stays selected. No adapter is promoted. The Qwen judge was not used.

Step 128 hash `209813199d07746b776749aa63868c2667eabf73e3e4512d453273da1f888bfe`. Step 256 hash `4cbc31d6bd6ad2151f6bb25cf07131683507df3166e9848db3b638314843e815`. Training took 1,534 seconds after a 206-second reference cache. Device memory peaked at 15,813 MiB. Shared memory stayed 0.

## Step 256 minus 12-pair full-document step 24

This is the primary scaling comparison. Lower style and perspective are closer to the reference. Paired intervals use seed 298 on the 24 development titles.

| Metric | 128-pair step 256 | 12-pair full-document | Difference |
| --- | ---: | ---: | --- |
| Full style | 0.590 | 0.611 | -0.020 [-0.060, +0.021] |
| First 200 words | 0.682 | 0.707 | -0.027 [-0.095, +0.040], n=22 |
| First 400 words | 0.587 | 0.639 | -0.061 [-0.129, +0.001], n=12 |
| Perspective | 0.517 | 0.486 | +0.031 [-0.066, +0.139] |
| Topic coverage | 0.842 | 0.794 | +0.048 [-0.010, +0.111] |
| Words | 782 | 879 | -97 [-356, +150] |
| Repetition | 0.0005 | 0.0003 | +0.000 [-0.001, +0.001] |
| Citations | 0.125 | 0.167 | -0.042 [-0.208, +0.125] |
| New digits | 22.9 | 18.4 | +4.5 [-4.6, +14.2] |
| Source 8-grams | 0.083 | 0.083 | 0 |
| Sentence-final | 7/24 | 9/24 | -0.083 [-0.333, +0.167] |
| Token cap | 8/24 | 5/24 | +0.125 [-0.125, +0.375] |
| End of turn | 16/24 | 19/24 | descriptive |

Full style and perspective both include zero. The comparison is unresolved. First-400 style points toward the 128-pair adapter and the interval includes zero. Sentence-final punctuation is descriptive.

Step 128 against the same control is the same pattern: style -0.017 [-0.059, +0.025], perspective +0.076 [-0.051, +0.207].

## Other step-256 comparisons

Against checkpoint 250, style is -0.069 [-0.180, +0.005] and perspective is -0.032 [-0.133, +0.074]. Both include zero.

Against the original 896-token DPO adapter, style is -0.001 [-0.073, +0.056]. Perspective is +0.110 [+0.018, +0.209]. The perspective interval excludes zero and favors the original adapter.

Against the original DPO replay at step 12, style is +0.025 [-0.027, +0.078] and perspective is +0.106 [-0.008, +0.222]. Both include zero.

Against unmodified Llama, style is -1.219 [-1.322, -1.127] and perspective is -0.205 [-0.333, -0.076]. New digits are +17.7 [+10.0, +26.2].

Against length-normalized DPO, style is +0.000 [-0.048, +0.051] and perspective is +0.074 [-0.006, +0.157]. Words are -280 [-490, -71].

## Reading

Increasing the preference set from 12 to 128 pairs, and the optimizer from 24 to 256 steps, did not establish a style or perspective change against matched full-document DPO. It did establish a worse perspective score than the original short-context DPO adapter. The two changes are confounded: the dataset, the step count, and the shuffled order all differ. This is a recipe comparison.
