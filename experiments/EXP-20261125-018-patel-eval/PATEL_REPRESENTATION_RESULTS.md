# Patel representation results

Paper: arXiv:2305.12696. LISA trains EncT5 with mean squared error on GPT-3 STYLEGENOME labels, 768 attribute probabilities. The paper does not condition generation on those attributes. EncT5 and GPT-3 are not local, and this session did not train EncT5.

The local adaptation in `EXP-20261125-013` prompts Llama for six targeted features and fits a linear head on frozen hidden states. The features are sarcasm, sentence fragment, active voice, passive voice, being polite, and positive tone. The first head was not saved. `EXP-20261125-018` repeats that fit on the same four prompted label vectors. Train mean squared error is 0.0417, the same value recorded for the original head. Most of those labels were zero.

## Held-out attribute scores

The repeat head was applied to texts it was not fit on. Every six-dimensional output rounds to 0.

| Group | Words | Mean attributes |
| --- | --- | --- |
| Held-out authentic Lemkin | 20, 25 | all 0 |
| Neutral paraphrases of those passages | 14, 24 | all 0 |
| Short slices | 20, 25 | all 0 |
| Twain opening | 25 | all 0 |
| Base-model draft | 37 | all 0 |
| Checkpoint 250 draft | 33 | all 0 |

The short slices are the full held-out passages, because both passages are shorter than 40 words. This run therefore does not separate style from length. It also does not separate authentic Lemkin from a paraphrase, from Twain, or from either model draft. The attributes do not show a stylistic contrast on these examples.

## Generation, kept separate

The earlier three-prompt probe changed the text: unconditioned, generic, and attribute-conditioned prompts were three different strings (`outputs_differ` true in `metrics/lisa.json`). That only shows the prompt string can change a short draft. It is not evidence that the attribute head improves style, and this evaluation does not add a generation claim.
