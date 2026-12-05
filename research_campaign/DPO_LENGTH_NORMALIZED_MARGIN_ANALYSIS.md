# Length-normalized margin analysis

Both formulations are computed on the same 12 frozen pairs for both adapters. The standard margin is `0.1 * (delta_chosen - delta_rejected)`. The normalized margin divides each delta by its supervised length and multiplies by `L0` 685. Losses are not compared as if they were the same progress measure. A balanced margin is not treated as better generation.

## Step 24 panel means

| Quantity | Full-document DPO | Length-normalized DPO |
| --- | ---: | ---: |
| Chosen sequence delta | +23.9 | +10.6 |
| Rejected sequence delta | -250.8 | -261.4 |
| Chosen per-token delta | +0.021 | +0.014 |
| Rejected per-token delta | -0.368 | -0.383 |
| Standard margin | 27.47 | 27.20 |
| Normalized margin | 26.62 | 27.24 |
| Pairs with positive standard margin | 12/12 | 12/12 |
| Correlation of standard margin with chosen length | 0.83 | 0.73 |
| Correlation of normalized margin with chosen length | 0.54 | 0.60 |

Mean margins are almost the same. Rejected-sequence suppression is slightly larger under length normalization, and chosen-sequence reinforcement is smaller. Per-token movement stays well under half a nat. Both objectives are saturated: the normalized loss is numerical zero from step 7, as the control loss was.

## The long pair

`blog:236` has 5062 supervised chosen tokens and 713 rejected tokens.

| Quantity | Full-document | Length-normalized |
| --- | ---: | ---: |
| Chosen delta | +140.5 | +33.3 |
| Rejected delta | -372.2 | -412.3 |
| Standard margin | 51.3 | 44.6 |
| Normalized margin | 37.7 | 40.1 |
| Rejected share of the absolute sequence change | 0.73 | 0.93 |

Normalization reduced how much the long chosen article was reinforced. It did not move the update onto the chosen side. The rejected draft absorbed more of the change. At step 12 the same pattern is already present: chosen delta +115 versus +32, rejected delta -241 versus -276.

## What changed and what did not

The correlation between the standard margin and chosen length fell from 0.83 to 0.73. The normalized margin itself still correlates about 0.60 with chosen length on the length-normalized adapter. Length normalization did not remove the length relationship, and it did not stop preference accuracy from reaching 12/12 or the loss from saturating.

Step 12 shows the same ordering. Full-document standard-margin correlation with length is 0.82, and the length-normalized adapter's is 0.69. Chosen reinforcement is already smaller at step 12 (+8.1 versus +18.9 sequence nats).

The generation comparison does not turn the smaller chosen update into a style or perspective gain that separates from the control. Margin shape and draft quality are separate results.
