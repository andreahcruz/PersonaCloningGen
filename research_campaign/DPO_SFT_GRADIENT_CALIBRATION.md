# Gradient calibration

The coefficient was fixed before any optimizer step. The 12 pair gradients were summed at a zero DPO margin, with no clipping. `lambda` is 24.288, so the weighted SFT gradient norm is 25 percent of the summed DPO gradient norm.

| Quantity | Value |
| --- | ---: |
| Unweighted summed DPO gradient norm | 1144.6 |
| Unweighted summed SFT gradient norm | 11.78 |
| Lambda | 24.288 |
| Weighted SFT gradient norm | 286.1 |
| Weighted fraction of the DPO norm | 0.250 |
| Cosine of the two summed gradients | 0.202 |

Per pair, the unweighted DPO norm is about 109 to 243. The unweighted SFT norm is about 0.80 to 3.41. The long article, `blog:236`, has the largest DPO norm (243) and the smallest SFT norm (0.80), because the SFT term divides by 5062 supervised tokens. A single lambda therefore gives short articles a larger SFT share than the long article. The 25 percent target holds for the sum, not for every pair.

The norms come from the bf16 chunked backward path. They are not the eager float32 gradients, and they do not pass the earlier 1e-3 or 0.01 equivalence gates. Those gates stay failed. The norms were finite and far above the `1e-8` stop line, so training proceeded with this fixed coefficient.
