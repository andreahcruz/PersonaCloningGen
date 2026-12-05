# Combined DPO plus SFT learning dynamics

Experiment `EXP-20261127-004-dpo-sft-combined`. Margins below are raw sequence-log-probability differences in nats before beta. The training loss uses 0.1 times that difference. The SFT loss is the mean token negative log probability of the authentic chosen completion. The two losses are recorded separately and are not interchangeable measures of progress.

## Losses and gradients

| Step | DPO loss | SFT loss | DPO gradient norm | Weighted SFT gradient norm | Cosine |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0.010 | 2.321 | 3.63 | 72.3 | 0.51 |
| 12 | 0.003 | 2.043 | 1.06 | 55.8 | 0.49 |
| 18 | 0.000 | 2.245 | 0.001 | 60.3 | 0.43 |
| 24 | 0.000 | 1.995 | 0.032 | 52.6 | 0.49 |

The DPO loss reached numerical zero by step 13 and stayed there. Mean SFT loss across the 24 steps was 2.164. The first pair's SFT loss was 2.052 and the last pair's was 1.995, so the absolute chosen-token NLL barely moved. After DPO saturation the DPO gradient collapsed and the weighted SFT gradient remained about 50 to 70. The cosine between the two component gradients stayed near 0.43 to 0.51. Final adapter L1 from initialization was 1354.75, against 1302.07 for the full-document control. The adapter update is larger, and it is a different update: the late steps are carried by the SFT term.

## Preference panel

At initialization every margin was 0. At step 12 the mean chosen delta was +40.1 and the mean rejected delta was -65.8, so the standard margin was 10.6. At step 24 the means were +79.4 and -63.4, so the standard margin was 14.3. Rejected-side share at step 24 is 0.44.

The matched full-document adapter at step 24 had mean chosen delta +23.9, rejected delta -250.8, and standard margin 27.5. Its rejected-side share was about 0.91. The combined objective reinforced the authentic sequences more and suppressed the rejected sequences much less. The standard margin is smaller because the rejected contribution shrank by more than the chosen contribution grew.

On `blog:236`, the 5,062-token chosen article, the combined adapter moved the chosen sequence by +198.5 nats and the rejected sequence by -87.2. Per-token log probability moved from -2.172 to -2.133 on the chosen article and from -1.915 to -2.037 on the rejection. The sequence sum is large because the article is long. The per-token change is small. The full-document adapter moved that same pair by +140.5 and -372.2. Combined training increased chosen reinforcement on the long article and sharply reduced its rejected suppression. Rejected-side share on that pair is 0.31, against about 0.73 for the full-document adapter.

## What the dynamics do and do not show

The SFT term continues to supply a gradient after the DPO loss has saturated. It changes the balance of the update toward the authentic response. It produces an adapter whose L1 displacement from checkpoint 250 exceeds the full-document adapter. The development scores then show that this stronger chosen-side movement coincided with a worse full-article style score than the matched control. The dynamics do not imply that more authentic-response reinforcement improves generated articles.
