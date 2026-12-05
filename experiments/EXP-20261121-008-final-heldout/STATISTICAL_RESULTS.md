# Statistical results

Paired difference: checkpoint 250 minus base. Seed 298. Clusters are `group_id`. One seed was stored on each test row, so the cluster count equals the pair count.

| Stratum | Metric | Pairs | Mean difference | 95% interval |
|---|---|---:|---:|---|
| Pooled | Full style | 32 | −1.098 | −1.254 to −0.944 |
| Pooled | First 200 words | 27 | −0.858 | −0.994 to −0.731 |
| Pooled | First 400 words | 13 | −0.667 | −0.893 to −0.441 |
| Pooled | Perspective | 32 | −0.156 | −0.261 to −0.050 |
| Pooled | Topic coverage | 32 | −0.061 | −0.139 to +0.010 |
| Pooled | Repetition | 32 | 0.000 | 0.000 to 0.000 |
| Pooled | Lexical overlap | 32 | +0.007 | +0.002 to +0.013 |
| Pooled | Tokens | 32 | +106.5 | −43.8 to +267.0 |
| Pooled | Sentence-final | 32 | +0.062 | −0.156 to +0.281 |
| Pooled | Citation artifact | 32 | +0.156 | 0.000 to +0.312 |
| Dear SaaStr | Full style | 16 | −1.305 | −1.503 to −1.111 |
| Dear SaaStr | First 200 words | 13 | −0.982 | −1.151 to −0.815 |
| Dear SaaStr | First 400 words | 4 | −1.003 | not estimated |
| Dear SaaStr | Perspective | 16 | −0.113 | −0.246 to +0.020 |
| Dear SaaStr | Topic coverage | 16 | −0.040 | −0.120 to +0.030 |
| Dear SaaStr | Tokens | 16 | +10.9 | −195.4 to +271.4 |
| Conventional | Full style | 16 | −0.891 | −1.089 to −0.705 |
| Conventional | First 200 words | 14 | −0.744 | −0.938 to −0.581 |
| Conventional | First 400 words | 9 | −0.517 | −0.792 to −0.278 |
| Conventional | Perspective | 16 | −0.198 | −0.360 to −0.037 |
| Conventional | Topic coverage | 16 | −0.081 | −0.217 to +0.040 |
| Conventional | Tokens | 16 | +202.1 | +4.5 to +406.8 |

The Dear SaaStr 400-word contrast has four pairs. `summarize_paired` does not estimate an interval below five pairs. The conventional token interval excludes zero. Its sign-flip p value is 0.075. The style intervals exclude zero in every stratum that has an interval.
