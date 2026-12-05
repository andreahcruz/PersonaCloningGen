# Statistical results

Paired intervals are 10,000 bootstrap resamples, seed 298, from `eval_tools.bootstrap_ci.summarize_paired`. A difference is right minus left. For style and perspective, a negative difference means the right-hand draft is closer to the reference. The practical style rule fixed before generation: a movement smaller than 0.05, or an interval wider than that band, is not a win. An interval that includes zero is not equivalence.

Confirmation primary contrast, Arm B minus Arm A, both under P2.

| Metric | Stratum | n | Mean | 95% interval | Excludes zero |
| --- | --- | ---: | ---: | --- | --- |
| Full style | all | 48 | −0.138 | [−0.287, −0.005] | yes |
| Full style | dear | 24 | −0.020 | [−0.163, +0.126] | no |
| Full style | conventional | 24 | −0.257 | [−0.513, −0.042] | yes |
| First 200 words | all | 37 | +0.012 | [−0.119, +0.140] | no |
| First 400 words | all | 17 | −0.029 | [−0.160, +0.072] | no |
| Perspective | all | 48 | −0.143 | [−0.291, −0.004] | yes |
| Words | all | 48 | +156 | [−1, +307] | no |
| Unsupported money | all | 48 | +6.15 | [+1.35, +13.56] | yes |
| Money per 1,000 words | all | 48 | +4.30 | [+0.29, +9.15] | yes |
| Shared 12-grams | all | 48 | −29.1 | [−66.6, −4.4] | yes |

The two style intervals that exclude zero are wider than ±0.05 and, for the pooled full draft, include effects below 0.05. The length-controlled style intervals include zero. The money and copying intervals exclude zero in the direction of more unmatched money and less copying for Arm B.

Development, same primary contrast, n=24: full style −0.098 [−0.379, +0.115]; unsupported money +4.08 [+0.75, +7.88]; shared 12-grams −8.75 [−25.29, +0.00]. Money agrees in sign with confirmation. Full style agrees in sign and does not exclude zero.

Cell means, intervals, and the remaining prompt contrasts are in `metrics/confirm_summary.json` and `metrics/dev_summary.json`. Scored rows are `metrics/confirm_scored.jsonl` and `metrics/dev_scored.jsonl`.
