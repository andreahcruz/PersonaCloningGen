# DPO scaling results

The rejection-source comparison selected base-model rejections for this run. That choice is exploratory. The checkpoint-250 rejection adapter did not improve style or perspective on the development screen and raised the citation-artifact rate to 0.50.

This run keeps every setting from the 12-pair base-rejection training except the number of unique pairs. Beta 0.1, learning rate 5e-6, AdamW weight decay 0.01, checkpoint-250 initialization, frozen reference log probabilities, rank-16 adapter, 896-token cap, and 24 optimizer steps. The set contains the original 12 articles plus the next 20 eligible train articles. A 64-pair run was not launched.

The adapter hash is `a0223737ab79cc7c256da1d28a9b6f937d072b6a2a5e25a535049d95481296d9`. Step-0 log probabilities matched the reference. Peak memory was 11,718.0 MiB. The final loss was about 0. The 12-article continued-SFT adapter is not a matched control for these 32 chosen articles, because it never trained on the added 20.

The screen is the same 24 development titles. It is not a selection screen.

| Arm | Full style | First 200 | Perspective | Words | Citations |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12-pair DPO | 0.592 | 0.678 | 0.407 | 935 | 0.08 |
| 32-pair DPO | 0.596 | 0.696 | 0.515 | 884 | 0.17 |
| Checkpoint 250 | 0.659 | 0.687 | 0.549 | 860 | 0.13 |

32-pair minus 12-pair:

- Full style +0.004, interval [−0.085, +0.077].
- Perspective +0.109, interval [+0.012, +0.201].

32-pair minus checkpoint 250:

- Full style −0.063, interval [−0.191, +0.027].
- Perspective −0.033, interval [−0.119, +0.048].

Holding the step count fixed and adding unique pairs did not improve on the 12-pair adapter. Perspective moved farther, and that interval is above zero. The full-style interval against checkpoint 250 now includes zero. More unique preferences at this budget did not help.
