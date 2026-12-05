# Mixing ablation

Four held-out Lemkin paraphrases, greedy 40-token rewrites. October style is lower when closer. These short scores are not compared with checkpoint 250's full articles.

| Arm | Style | Perspective | Words |
| --- | ---: | ---: | ---: |
| Base, coefficients zero | 2.824 | 0.933 | 32.2 |
| Twain only | 3.814 | 1.491 | 20.8 |
| Austen only | 2.938 | 0.944 | 27.2 |
| Uniform 0.5 | 3.338 | 1.040 | 29.5 |
| Learned signed layer mix | 3.501 | 0.971 | 19.8 |
| Direct Lemkin LoRA | 7.089 | 1.234 | 16.5 |

The learned mixture is farther from Lemkin than the untouched base on this four-example transfer. The direct 12-step Lemkin LoRA is farther still. Twain and Austen each change the base logits, so the controls are not copies of one another.
