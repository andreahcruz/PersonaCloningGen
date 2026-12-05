# Token exposure

Counts are completion tokens after the prompt mask. Each pair is used twice, so a 24-step run shows each length twice. The totals below are one pass over the 12 pairs. End-of-turn is included only when that token is inside the packed sequence.

## Restored articles

Eight chosen articles already fit at 896 tokens, and they are byte-for-byte the same sequences in both arms. Four chosen articles were cut at 896 and are complete at 5,137:

| Pair | Short chosen completion | Full chosen completion | Tokens restored | Short end-of-turn | Full end-of-turn |
| --- | ---: | ---: | ---: | --- | --- |
| `blog:236` | 821 | 5,062 | 4,241 | dropped | supervised |
| `blog:460` | 832 | 1,260 | 428 | dropped | supervised |
| `blog:1842` | 826 | 857 | 31 | dropped | supervised |
| `blog:2189` | 832 | 1,006 | 174 | dropped | supervised |

No rejected response was truncated in either arm. Rejected completion tokens stay 8,163 in total. Chosen completion tokens go from 8,243 to 13,117. The added 4,874 tokens are authentic article text plus the four restored end-of-turn tokens, not a new rejection and not an appended stop token on a cut span.

## Length balance

| | Short 896 | Full 5,137 |
| --- | ---: | ---: |
| Chosen completion tokens | 8,243 | 13,117 |
| Rejected completion tokens | 8,163 | 8,163 |
| Chosen end-of-turn tokens supervised | 8 of 12 | 12 of 12 |
| Rejected end-of-turn tokens supervised | 12 of 12 | 12 of 12 |
| Chosen sequences truncated | 4 | 0 |
| Mean chosen/rejected completion ratio | 1.004 | 1.526 |
| Largest ratio | 1.316 (`blog:460`) | 6.519 (`blog:236`) |

The short arm is nearly balanced in total tokens because the four cuts remove the long tail of the chosen articles. The full arm keeps those tails. `blog:236` alone is 5,062 supervised chosen tokens against 713 rejected tokens. Over 24 steps that article is seen twice, so 10,124 of the full arm's chosen-token exposures are that one article. The other eleven pairs move the mean ratio only from 1.004 to about 1.07 if `blog:236` is left out. The length imbalance is concentrated, not spread evenly across the set.

Six chosen articles that already fit at 896 supervise an end-of-turn token after text that is not a clean sentence ending: a colon, a period followed by U+FEFF, a closing quote, a short closer, a URL, and a parenthesis. Those tokens were already in the short arm. The full arm adds four end-of-turn tokens at the actual stored endings of the restored articles. It does not add stop tokens after truncated text.

Per-token chosen log probabilities at step 0 are −2.197 on the short arm and −2.200 on the full arm. The extra tokens are not a different average difficulty. They are additional supervised positions of the same articles.
