# Popp mechanism evaluation

Paper: arXiv:2610.03163. Local run: `EXP-20261125-015`, evaluated in `EXP-20261125-017`. The saved directions are `D:\hf-models\literature\EXP-20261125-015\directions.pt`. Checkpoint 250 was not modified.

## What was fit

The steering predictor and the LoRA hypernetwork were fit to four Lemkin target passages and their PEGASUS paraphrases. The author condition is one averaged Wegmann STYLE embedding of those Lemkin passages. Twain was not a training author. STAR is not local, and the intervention is layer 16 rather than a validation-chosen layer subset. The paper's neutral text is the model's own generation of the same content. This run uses the existing paraphrases. Content-word overlap on the four training pairs is 0.538, 0.286, 0.278, and 0.500.

The original hypernetwork weights were not saved. Only the Lemkin factors were saved. A four-step repeat fit on the same four Lemkin texts was run to test the mechanism. It is not the saved network and it is not held-out author generalization.

## Mechanism checks

| Check | Result |
| --- | --- |
| Saved directions reload | Maximum absolute difference 0 |
| Effective `q` update, saved factors | Absolute sum 867.85 |
| Logits with saved factors versus the untouched forward | Maximum absolute change 0.281 |
| Repeat-fit gradient | 0.455 on the last of four steps |
| Repeat-fit factor change from initialization | Absolute sum 102.22 |
| Lemkin versus Twain factors after that Lemkin-only fit | Absolute sum 0.98 |

The saved factors are nonzero and reach the forward pass. The repeat fit moves the predictor. A different author embedding barely moves the factors after a Lemkin-only fit, so this run does not show author-conditioned adapters. The original training record still stands: steering gradient 6.75, hypernetwork gradient 3.53, predicted-factor absolute sum 262.01, and cosine between the manual and predicted vectors −0.011.

## Contrastive steering

Full strength of the manual vector previously produced an empty 48-token draft. That was a strength failure. This run calibrated λ in {0, 0.05, 0.1, 0.2, 0.4} on two train-only continuation prompts, 64 greedy tokens, before any development score. Collapse means fewer than 12 words or repetition above 0.2.

| λ | Words | Repetition | Collapsed |
| ---: | --- | --- | --- |
| 0 | 53, 47 | 0, 0 | no |
| 0.05 | 57, 49 | 0.08, 0 | no |
| 0.1 | 57, 40 | 0.08, 0 | no |
| 0.2 | 50, 48 | 0.535, 0 | yes |
| 0.4 | 52, 41 | 0, 0 | no |

The frozen strength is 0.4, the largest scale that did not collapse. The curve is not monotone: 0.2 collapsed on one calibration prompt and 0.4 did not. Development scoring used blog:1051, blog:1055, blog:1062, and blog:107, 192 greedy tokens.

| Arm | Style | Perspective | Topic | Repetition | Collapsed |
| --- | ---: | ---: | ---: | --- | --- |
| No steering | 2.813 | 1.153 | 0.950 | 0.015, 0, 0, 0 | no |
| Random, matched norm, λ 0.4 | 3.193 | 1.202 | 0.850 | low | no |
| Unmatched style direction, λ 0.4 | 2.293 | 0.808 | 0.681 | 0 | no |
| Content-matched direction, λ 0.4 | 3.061 | 1.020 | 1.000 | low | no |

Content-matched steering at the frozen strength no longer emits an empty draft. It also does not improve style over no steering on these four drafts. The unmatched direction is closer on style and farther on topic. Word counts stay near 130–160, so these drafts fill the 192-token budget rather than stopping at the first token. These numbers are not full-article scores and are not comparable to checkpoint 250's full-article distance.

## Predicted steering at a longer budget

The earlier 48-token greedy draft had style 2.803 with the predicted vector and 4.062 without it. At 192 tokens the same saved vector has style 2.415, but repetition is 0.823, 0.709, 0.786, and 0.683, and topic coverage is 0.194. All four drafts meet the collapse rule. The short-passage style number does not survive as usable generation.

The same vector on checkpoint 250, without changing the adapter, moves 192-token style from 1.099 to 1.840 and raises repetition to 0.557–0.733. Topic coverage falls from 0.761 to 0.399. Predicted steering does not retain an advantage beyond the very short draft, on the base model or on checkpoint 250.

## Candidate decision

Predicted steering and the predicted LoRA do not earn a place in the future independent comparison. The gradient and the nonzero factor update show that the mechanism runs. They do not show a generation improvement once the budget is long enough for repetition to appear. No few-shot author claim is supported.
