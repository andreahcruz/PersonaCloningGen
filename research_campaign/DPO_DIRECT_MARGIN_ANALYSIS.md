# Direct DPO margins

Margins here are raw sequence-log-probability differences, in nats, before beta. The loss uses `0.1` times that difference. Chosen and rejected contributions are the change from the frozen unmodified Llama reference. A rejected-side share is the absolute rejected change divided by the sum of the absolute chosen and rejected changes.

The fresh LoRA was a no-op at initialization. Every `lora_B` entry was 0. The first chosen log probability matched the adapter-disabled reference exactly, difference 0.0. Seed 298 was the declared initialization seed. Checkpoint 250 was not loaded.

## Where the two runs start

| | Direct, unmodified Llama | Optimized 896, checkpoint 250 |
| --- | ---: | ---: |
| Chosen log probability per token, step 0 | −2.608 | −2.197 |
| Rejected log probability per token, step 0 | −1.120 | −1.446 |
| Step-1 loss | 0.693 | 0.693 |
| Step-24 loss | 0.082 | numerical zero |
| Step-24 adapter L1 from initialization | 2,229 | 1,305 |
| Panel chosen change at step 24 | +15.2 nats | +13.1 nats |
| Panel rejected change at step 24 | −12.1 nats | −254.7 nats |
| Rejected share of absolute movement | 0.44 | 0.95 |

The base model gives the authentic articles lower per-token probability than checkpoint 250 does, and it gives its own rejected drafts higher per-token probability. The rejected responses were sampled from this same base model, so the reference already prefers them. Checkpoint 250 has the opposite tilt: the rejected drafts are less likely, and a few updates drive their sequence probability down by hundreds of nats.

## Direct trajectory

Mean panel changes:

| Step | Chosen side | Rejected side | Rejected share | Chosen per token | Rejected per token |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | — | −2.608 | −1.120 |
| 12 | +4.4 | −2.6 | 0.37 | −2.601 | −1.124 |
| 24 | +15.2 | −12.1 | 0.44 | −2.585 | −1.138 |

Two of the 24 on-step raw margins were not positive. The mean training loss across the 24 steps is 0.416. The final step still has loss 0.082 and a raw margin of 24.6 nats on that one pair, split +17.9 chosen and −6.7 rejected. Gradient norms stay large enough to move the adapter. The checkpoint-250 run had already saturated the logistic loss by step 6, after which the gradient vanished and almost all further movement was rejected-side probability accumulated before saturation.

The approximately 95 percent rejected-side contribution does not appear when training starts from unmodified Llama. Both sides move, the chosen side moves at least as much in nats, and per-token probabilities barely change because the sequences are hundreds of tokens long. A balanced margin is not evidence that the drafts will look more like Lemkin. The per-token chosen probability is still about −2.59 after 24 steps, against −2.18 for the checkpoint-250 DPO run.

The adapters are also not the same object. One starts from a zero `lora_B` on the base model. The other starts from a LoRA that has already been trained as checkpoint 250. The learning rate, beta, pair file, and step count match. The amount of prior author-specific training does not. A larger L1 on the fresh adapter is movement in a randomly initialized A matrix, not a larger stylistic effect.

Device use peaked at 13,623 MiB of 16,303. Peak allocated memory was 7,775 MiB. Shared GPU memory stayed 0. The 24 steps took 117 seconds after an 11.8 second reference pass. Every saved checkpoint is in `metrics/direct_identity.json`. Checkpoint 250 and the original DPO adapter hashes were unchanged.
