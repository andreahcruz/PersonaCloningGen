# Length-normalized DPO results

Experiment `EXP-20261127-003-dpo-length-normalized`. One training run. The matched control is the existing full-document sequence-summed adapter and was not retrained. Checkpoint 250 stays selected. No adapter is promoted. The termination branch stays closed. The Qwen judge was not used.

## Training

`L0` is 685, the median of the 24 supervised completion lengths. Policy and reference are checkpoint 250. Fresh reference log probabilities matched the stored full-document references with a maximum gap of 0, and a second policy pass matched with a gap of 0. Step 24 hash `7c2fe869985cedf62761d06341e6dee52713ab02d5a1908f42128cd8c17205e1`. Checkpoint 250 and the full-document step-24 adapter were unchanged. Training took 151 seconds after a 15-second reference pass. Peak allocated memory was 9151 MiB. Device memory peaked at 14255 MiB. Shared memory stayed 0. Every gradient was finite.

The normalized loss fell from 0.693 at step 1 to numerical zero by step 7. The full-document control did the same under its own loss. Those loss numbers are not a comparison of progress. Mean gradient norm was 11.9, against 13.0 for the control. Final adapter L1 from initialization was 1321, against 1302.

The 1e-3 absolute gradient test and the 0.01 relative-L2 gate remain failed.

## Generation, step 24 minus full-document step 24

This is the principal comparison. Lower style and perspective scores are closer to the reference. Paired intervals use seed 298 on 24 development titles.

| Metric | Length-normalized | Full-document | Difference |
| --- | ---: | ---: | --- |
| Full style | 0.590 | 0.610 | -0.021 [-0.055, +0.015] |
| First 200 words | 0.724 | 0.707 | +0.015 [-0.021, +0.052], n=23 |
| First 400 words | 0.606 | 0.639 | -0.037 [-0.077, +0.003], n=18 |
| Perspective | 0.443 | 0.486 | -0.043 [-0.133, +0.043] |
| Topic coverage | 0.832 | 0.794 | +0.038 [-0.015, +0.098] |
| Words | 1062 | 879 | +183 [-1, +373] |
| Citations | 0.292 | 0.167 | +0.125 [-0.125, +0.375] |
| New digits | 22.5 | 18.4 | +4.0 [-2.7, +11.3] |
| Source 8-grams | 0.083 | 0.083 | 0 |
| Sentence-final | 10/24 | 9/24 | +0.042 [-0.208, +0.292] |
| Token cap | 8/24 | 5/24 | +0.125 [-0.083, +0.333] |

Style and perspective point toward the length-normalized adapter and the intervals include zero. Word count, citations, and new digits point the other way, and those intervals also include zero. Step 12 against full-document step 12 is the same pattern: style -0.006 [-0.076, +0.062], perspective -0.064 [-0.151, +0.030].

Against checkpoint 250, step 24 perspective is -0.106 [-0.200, -0.011] and style is -0.069 [-0.197, +0.018]. The full-document arm's perspective interval against checkpoint 250 includes zero, -0.062 [-0.179, +0.062]. That does not make length normalization better than the matched control. Against the original 896-token DPO adapter, style is -0.002 [-0.087, +0.061] and perspective is +0.036 [-0.050, +0.126]. Against unmodified Llama, style is -1.220 [-1.320, -1.126] and perspective is -0.280 [-0.415, -0.151]. Citations against Llama are +0.250 [+0.042, +0.458].

## Interpretation

Length normalization did not establish a better author-personalization tradeoff than full-document DPO. It also did not establish a worse one. The margin analysis shows a smaller chosen-side update on the long article and a still-dominant rejected-side update. Substantive completion remains unresolved. Sentence-final counts are descriptive.

No further repair is started.
