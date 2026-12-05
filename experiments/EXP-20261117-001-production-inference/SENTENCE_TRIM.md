# Sentence-boundary trim

The procedure is `config/sentence_trim.py`. It runs only when the stop reason is the token cap. EOS text is returned unchanged. Text that already ends on a sentence terminator is returned unchanged.

The cut is the last `.`, `!`, `?`, or ellipsis that is not inside a URL or a decimal, not after an abbreviation or a single letter, and not on a hashtag-only or heading line. Closing quotes stay with the sentence. Earlier sentences are not rewritten. If the kept text would be under half of the original, the draft is left unchanged. A plausible ending requires the sentence-final gate, a last line that is not a heading, hashtag block, or bare URL, and at least eight words.

Saved development baselines from EXP-20261116-004, checkpoint 250 only:

| | Before | After |
| --- | ---: | ---: |
| Drafts | 8 | 8 |
| Actually trimmed |  | 1 |
| Left unchanged because of EOS |  | 6 |
| Sentence-final rate | 0.75 | 0.875 |
| Mean style distance | 0.643 | 0.643 |
| Style change on the trimmed draft |  | −0.0006 |
| Mean words | 313.5 | 312.25 |
| Plausible ending |  | 0.875 |

The higher sentence-final rate is the gate seeing a shorter string. It is not evidence that the narrative gained a conclusion it did not already have. The same optional cleanup on the new budget drafts raises the sentence-final rate in the length-capped cells and moves style distance by about 0.00 to 0.01 on the ceilings kept for production. The rejected 91-token X cell moved farther (0.673 to 0.704) because those posts were short. Cleanup stays optional, off for EOS, and the original generation is always logged.
