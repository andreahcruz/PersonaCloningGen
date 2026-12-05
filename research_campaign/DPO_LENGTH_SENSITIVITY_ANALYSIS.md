# Length sensitivity

Slices were fixed before the length-normalized drafts were scored. Dear SaaStr versus conventional uses the frozen topic stratum, 12 titles each. Short versus long uses the median word count of the existing checkpoint 250 development drafts, 801.5 words, 12 titles each. The comparison inside each slice is length-normalized step 24 minus full-document step 24. Intervals that include zero are not a subgroup win. Token-cap counts are descriptive.

## Predeclared slices

| Slice | Style | First 200 | Perspective | Words |
| --- | --- | --- | --- | --- |
| Dear SaaStr | -0.028 [-0.084, +0.030] | +0.012 [-0.039, +0.071], n=11 | -0.049 [-0.165, +0.062] | +249 [-42, +539] |
| Conventional | -0.014 [-0.050, +0.027] | +0.019 [-0.031, +0.066] | -0.037 [-0.183, +0.084] | +117 [-107, +364] |
| Checkpoint 250 short | -0.028 [-0.083, +0.024] | +0.025 [-0.021, +0.084], n=11 | -0.066 [-0.211, +0.067] | +249 [-7, +504] |
| Checkpoint 250 long | -0.013 [-0.052, +0.033] | +0.007 [-0.043, +0.055] | -0.021 [-0.137, +0.082] | +117 [-138, +408] |

Every style and perspective interval includes zero. The short-title slice has the larger perspective point estimate and the larger word-count point estimate. Neither interval excludes zero. Fixed-length style does not reverse the full-article result: first-200 differences stay inside intervals that include zero, and first-400 on the full panel is -0.037 [-0.077, +0.003], n=18.

## Stops

| Arm | End of turn | Token cap | Sentence-final | Mean words |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 18/24 | 6/24 | 13/24 | 860 |
| Original DPO | 17/24 | 7/24 | 10/24 | 935 |
| Full-document step 24 | 19/24 | 5/24 | 9/24 | 879 |
| Length-normalized step 12 | 15/24 | 9/24 | 8/24 | 928 |
| Length-normalized step 24 | 16/24 | 8/24 | 10/24 | 1062 |

The length-normalized step-24 drafts are longer and hit the token cap more often. Sentence-final punctuation stays a descriptive count.

## Existing termination prefixes

The frozen 24-family diagnostic was repeated. No new termination pairs were built. Length-normalized step 24 minus full-document step 24:

| Context | Length-normalized | Full-document | Difference |
| --- | ---: | ---: | --- |
| Interrupted end-of-turn | -22.75 | -22.73 | -0.019 [-0.077, +0.024] |
| Authentic next token | -1.868 | -1.869 | +0.001 [-0.014, +0.014] |
| Interior boundary | -15.54 | -15.55 | +0.009 [-0.016, +0.033] |
| Natural ending | -1.919 | -1.899 | -0.020 [-0.056, +0.011] |

Checkpoint 250's natural-ending mean on the same prefixes is -1.264. Both DPO adapters sit near -1.9. Length normalization did not move termination relative to the matched control. These probabilities are not a completion result.
