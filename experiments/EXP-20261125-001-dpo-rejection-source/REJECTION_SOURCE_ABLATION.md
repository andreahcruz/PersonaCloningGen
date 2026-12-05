# Rejection-source ablation

Both runs use the same 12 authentic articles, the same checkpoint-250 initialization, beta 0.1, learning rate 5e-6, AdamW with default weight decay 0.01, 24 steps, and a 896-token cap. The continued-SFT control is the preserved adapter from EXP-20261124-001. It was not retrained. The new adapter is `e04518acc68d055547043fb01216bce3bab5f945f12257a380003e0ccc4712e9`. Step-0 log probabilities matched the frozen reference. The first gradient norm was 117.15. The final loss was about 0. Peak memory was 11,721.2 MiB. Checkpoint 250 weights were unchanged.

This comparison uses the same 24 development titles as the first DPO screen. It is exploratory. It is not an independent validation and not a selection screen.

| Arm | Full style | First 200 | Perspective | Topic | Words | Sentence-final | Citations | New digits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base-rejection DPO | 0.592 | 0.678 | 0.407 | 0.820 | 935 | 0.42 | 0.08 | 17.7 |
| Checkpoint-rejection DPO | 0.698 | 0.709 | 0.520 | 0.783 | 573 | 0.42 | 0.50 | 13.6 |
| Continued SFT | 0.751 | 0.778 | 0.629 | 0.807 | 527 | 0.38 | 0.29 | 14.2 |
| Checkpoint 250 | 0.659 | 0.687 | 0.549 | 0.839 | 860 | 0.54 | 0.13 | 16.9 |

Checkpoint-rejection minus base-rejection:

- Full style +0.107, interval [−0.013, +0.223].
- Perspective +0.113, interval [+0.006, +0.229].
- Words −362, interval [−568, −133].

Checkpoint-rejection minus checkpoint 250:

- Full style +0.039, interval [−0.119, +0.173].
- Perspective −0.029, interval [−0.141, +0.099].
- Words −287, interval [−499, −63].
- Topic coverage −0.056, interval [−0.130, +0.017].

The checkpoint-250 negatives do not reproduce the base-rejection movement. Perspective is farther than the base-rejection adapter, and that interval is above zero. Citation artifacts rise to 0.50. The base-rejection construction remains the one associated with the exploratory style and perspective movement.
