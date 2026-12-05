# Full blog-corpus DPO results

Experiment `EXP-20261127-007-dpo-full-blog`. One run. The frozen set has 1,577 eligible titled train families, hash `10e0fe581cd0e97bd6aa74323240063f3ba2336a44bc053905faa6109e2977fd`. One hundred forty-five rejections were reused and 1,432 were newly generated. Init and frozen reference are checkpoint 250. Learning rate is the locked 5e-7. Sequence-summed DPO. Two passes, 3,154 optimizer steps. Checkpoint 250 still matches the candidate lock. No adapter is selected from this panel.

## Training

Wall time was 13,853 seconds. Mean step time was 3.28 seconds. Executed supervised tokens were 6,067,994. Chosen completions truncated at 5,137 tokens: 11. Rejected completions truncated: 0. Chosen texts ending in the end-of-turn token: 1,566. Rejected texts ending in that token: 1,577. Peak device memory was 14,802 MiB. Shared memory stayed 0. Final adapter L1 from checkpoint 250 was 797.

The stored loss is pre-update. The first loss below 0.001 was step 41, the same step as the 128-pair run at this learning rate. Step 32 loss was 0.0078, margin 4.85, gradient norm 3.45, update norm 0.00163, L1 272. From step 394 onward the printed pre-update loss is 0. Step 1,577 loss was 0, margin 17.68, update norm 0.00007, L1 740. Step 3,154 loss was 0, margin 21.73, update norm 0.00004, L1 797.

Panel means against checkpoint 250, in nats:

| Step | Chosen | Rejected |
| ---: | ---: | ---: |
| 0 | 0 | 0 |
| 1,577 | -3.76 | -183.71 |
| 3,154 | -4.52 | -204.44 |

The second pass added a small further rejected-side move. Chosen sequences became slightly less likely. Rejected suppression still dominates. A larger corpus did not keep the objective away from saturation under this recipe.

Hashes: step 32 `42c12f581f620b6533bddd442e2c4726ad1859ca4213716ef0918c38ddf670a3`; step 394 `c5b16785d1dc477d0256bc9a980cfa07113259f0111e690ead148faf5cfc2791`; step 789 `e6249d380ddc0724977ea01f61c7f92de22cfbb0756dd79b5ee84d30ce66e1c9`; step 1,577 `ad9d4bca1c2894d739084be151dcda10c164742394c555ac9999538a6da4ca95`; step 3,154 `957016262fdfa23ca250db02f650dea45c0e7d93edc91e9b0763654e782b96a4`.

## Development means

Lower style and perspective are closer to the author. Only steps 1,577 and 3,154 were generated. Intermediate checkpoints were kept and not scored.

| Arm | Style | First 200 | First 400 | Perspective | Topic | Words | Citations | Source | New digits | Sentence-final | Cap | End of turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pass 1 | 0.583 | 0.645 | 0.609 | 0.434 | 0.859 | 869 | 0.250 | 0.083 | 20.54 | 11/24 | 3/24 | 21/24 |
| Pass 2 | 0.585 | 0.651 | 0.558 | 0.541 | 0.801 | 822 | 0.125 | 0.083 | 19.71 | 6/24 | 5/24 | 19/24 |

## Pass 2 comparisons

Paired bootstrap, seed 298. An interval that includes zero is unresolved.

| Contrast | Style | Perspective |
| --- | --- | --- |
| Pass 2 minus checkpoint 250 | -0.074 [-0.197, +0.017] | -0.008 [-0.127, +0.118] |
| Pass 2 minus original 12-pair DPO | -0.007 [-0.088, +0.064] | +0.134 [+0.002, +0.272] |
| Pass 2 minus 5e-6 128-pair step 256 | -0.005 [-0.057, +0.058] | +0.023 [-0.103, +0.161] |
| Pass 2 minus 5e-7 128-pair step 256 | -0.016 [-0.071, +0.041] | +0.074 [-0.095, +0.237] |
| Pass 2 minus 12-pair full-document step 24 | -0.026 [-0.069, +0.026] | +0.054 [-0.078, +0.195] |

Full style does not exclude zero against any of those controls. Perspective against the original 896-token adapter excludes zero and favors the original adapter. Perspective against checkpoint 250, both 128-pair adapters, and the 12-pair full-document adapter includes zero.

Other pass-2 contrasts that exclude zero: first-400 style versus checkpoint 250 is -0.041 [-0.086, -0.001], n=16; first-200 style versus full-document step 24 is -0.057 [-0.110, -0.005], n=22; first-400 style versus that same control is -0.091 [-0.145, -0.038], n=14. Those prefixes are not the full-article primary. Sentence-final punctuation versus checkpoint 250 is -0.292 [-0.542, -0.042], and versus the 5e-7 128-pair adapter is -0.292 [-0.542, -0.042]. That rate is descriptive. Words, citations, source overlap, new digits, repetition, and token-cap hits versus the primary controls include zero, except where a bound is exactly zero.

## Pass 1 comparisons

| Contrast | Style | Perspective |
| --- | --- | --- |
| Pass 1 minus checkpoint 250 | -0.076 [-0.194, +0.005] | -0.115 [-0.212, -0.024] |
| Pass 1 minus original 12-pair DPO | -0.009 [-0.086, +0.051] | +0.027 [-0.072, +0.121] |
| Pass 1 minus 5e-6 128-pair step 256 | -0.007 [-0.051, +0.036] | -0.083 [-0.181, -0.002] |
| Pass 1 minus 5e-7 128-pair step 256 | -0.018 [-0.056, +0.019] | -0.032 [-0.171, +0.087] |
| Pass 1 minus 12-pair full-document step 24 | -0.028 [-0.067, +0.011] | -0.052 [-0.151, +0.040] |

Pass 1 perspective versus checkpoint 250 excludes zero and favors pass 1. Pass 1 perspective versus the 5e-6 128-pair adapter also excludes zero and favors pass 1. Full style still includes zero in every contrast. Pass 2 minus pass 1 is style +0.002 [-0.043, +0.051] and perspective +0.106 [+0.026, +0.203]. The second pass is farther from the author on perspective. The first-pass checkpoint is retained. It is not selected, and the intermediate saves at steps 32, 394, and 789 were not scored.

## Reading

Extensive blog-only preference training did not establish a full-article style gain over checkpoint 250, the original 12-pair adapter, either 128-pair adapter, or the 12-pair full-document adapter. The first pass moved perspective closer to the author than checkpoint 250 on this reused development panel. The second pass removed that separation. Dataset size alone did not improve the second-pass drafts. Checkpoint 250 stays selected.
