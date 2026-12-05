# Generation-integrity diagnostic

The classifier is frozen in `experiments/EXP-20261129-001-dpo-multitask-extend/config/completion_diagnostic.py`. It was not retuned for this selection. It is descriptive. It is not a promotion gate. The Qwen completion judge is not used.

A draft is high-confidence incomplete when it is empty, has an odd count of straight or curly double quotes, ends in a comma, colon, or semicolon, ends in a dash, or ends in a fixed function word. A sentence-final mark is a closing period, question mark, or exclamation point, including one of those before a closing quote or parenthesis. Every other ending is an abstention. An abstention is not a pass. A sentence-final mark is not substantive completion. A missing mark is not an unfinished article. A token-cap stop is not a confirmed mid-sentence cut. A natural end-of-turn token is not substantive completion.

## Validation, held separate from the rules

Calibration used 20 authentic sentence-final articles and did not change the rules. On the next 20 sentence-final articles, the incomplete flag fired 0 times. On 20 copies of those articles deliberately cut and ended with a comma, it fired 20 times. On 20 authentic endings that the same rules already called abstentions, it fired 0 times. That is a check against this synthetic cut and against unconventional authentic endings. It does not establish semantic coherence.

## Stored development drafts

High-confidence incomplete counts, out of 24:

| Arm | Incomplete | What was flagged |
| --- | ---: | --- |
| Checkpoint 250 | 1 | dangling punctuation |
| Original 12-pair DPO | 2 | one unclosed quote, one dangling punctuation |
| Full-blog pass 1 | 1 | dangling punctuation |
| Full-blog pass 2 | 1 | dangling punctuation |
| Multitask pass 1 | 2 | dangling punctuation |
| Multitask pass 2 | 3 | two dangling punctuation, one unclosed quote |
| Multitask pass 3 | 2 | one dangling punctuation, one dangling function word |

## Independent panel

The same classifier was applied to all 512 independent drafts. Counts are out of 128 drafts per adapter.

| Arm | Incomplete | Sentence-final class | Abstain | Token cap | End of turn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 14 | 59 | 55 | 41 | 87 |
| Original 12-pair DPO | 17 | 46 | 65 | 67 | 61 |
| Full-blog pass 1 | 14 | 43 | 71 | 68 | 60 |
| Multitask pass 2 | 23 | 39 | 66 | 63 | 65 |

Checkpoint 250's incomplete drafts are 7 unclosed quotes, 4 dangling function words, and 3 dangling punctuation marks. The original adapter has 10 dangling function words, 4 unclosed quotes, and 3 dangling punctuation marks. Full-blog pass 1 has 10 dangling function words, 3 unclosed quotes, and 1 dangling dash. Multitask pass 2 has 10 dangling function words, 6 dangling punctuation marks, 4 unclosed quotes, and 3 dangling dashes.

Family-averaged incomplete rates versus checkpoint 250 include zero for every alternative. Token-cap rates are higher for every alternative, and those intervals exclude zero. That is a practical generation concern. It is not a promotion gate, and a cap hit is not itself a confirmed mid-sentence cut.
