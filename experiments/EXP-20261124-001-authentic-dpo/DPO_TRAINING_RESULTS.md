# Authentic-article DPO

This is preference optimization toward authentic Jason Lemkin articles. It is not a human judgment of factual quality, and it is not a content-preserving style transfer. The invalid pair files from earlier experiments were not used.

## Data

See `DPO_DATA_MANIFEST.md`. Training uses the 12 base-model rejections. The 12 checkpoint-250 rejections are a separate construction and were not the training objective.

Sequences are truncated to 896 tokens. Prompt tokens are excluded from the DPO sum and from the SFT labels.

## Configuration

Initialization is a saved copy of checkpoint 250. The original checkpoint directory was hashed before and after training and did not change. Reference log probabilities were computed with that frozen adapter and cached. At step 0, before any update, the policy log probabilities matched the cache exactly: chosen difference 0.0 and rejected difference 0.0.

The objective is the DPO logistic loss with beta 0.1. Learning rate 5e-6, 24 steps, one pair per step. The first backward had gradient norm 108.65. The watched adapter weight moved by L1 0.272. Reloading the saved adapter matched that weight with maximum absolute difference 0.0.

| Adapter | SHA-256 | Last loss |
| --- | --- | ---: |
| DPO | `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025` | ~0 |
| Continued SFT | `e9b6905c01ec7f48103febf65367fcabd173015059c90c98d70b014969917fdc` | 1.995 |

Peak allocated memory was 11,721.6 MiB. The run took about 93 seconds after the reference pass. The final DPO loss near zero means the 12-pair policy separated chosen from rejected inside this truncated sample. That is a fit to the pilot, not a confirmed preference result.

## Evaluation

Twenty-four development titles. Lower style and perspective distances are closer to the October reference. Checkpoint 250 was not regenerated. This run was not registered as a selection screen, so checkpoint 250 stays selected even where an interval favors the new adapter.

| Arm | Full style | First 200 | Perspective | Topic | Words | Sentence-final | Citations | Source 8-grams | New digits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DPO | 0.592 | 0.678 | 0.407 | 0.820 | 935 | 0.42 | 0.08 | 0.08 | 17.7 |
| Continued SFT | 0.751 | 0.778 | 0.629 | 0.807 | 527 | 0.38 | 0.29 | 0.08 | 14.2 |
| Checkpoint 250 | 0.659 | 0.687 | 0.549 | 0.839 | 860 | 0.54 | 0.13 | 0.21 | 16.9 |

DPO minus continued SFT:

- Full style −0.159, interval [−0.268, −0.054].
- Perspective −0.222, interval [−0.337, −0.112].
- Words +408, interval [+222, +601].
- Topic coverage, repetition, source overlap, and new digits have intervals that include zero.

DPO minus checkpoint 250:

- Full style −0.067, interval [−0.121, −0.023].
- First-200 style −0.025, interval [−0.073, +0.023].
- Perspective −0.142, interval [−0.225, −0.058].
- Topic coverage −0.019, interval [−0.084, +0.042].
- Words +75, interval [−175, +330].
- Source 8-grams −0.125, interval [−0.375, 0].
- New digits +0.79, interval [−5.2, +6.6].

Continued SFT minus checkpoint 250 has full-style +0.092, interval [−0.049, +0.215], and the drafts are shorter by 333 words, interval [−566, −100]. The DPO movement is not reproduced by the matched chosen-only update.

Repetition stays near zero. Source overlap does not rise. Citation artifacts are 0.08 for DPO and 0.29 for continued SFT. New numbers are similar to checkpoint 250. The preference pairs still differ in facts and length; those differences were measured and were not used as a rejection gate.

