# Termination on the development titles

A nonempty draft is not a finished article. Sentence-final means the scored text ends on sentence punctuation. Token-cap means the draft used all 2,008 new tokens. Where the explicit cap flag was missing, the cap is inferred from `generated_tokens >= 2008`. That inference matches the explicit flag on every arm that stored both. End-of-sequence identity was not stored for the historical arms, so those counts are unavailable. No arm produced an empty draft. No other stop condition was recorded.

| Arm | End of sequence | Token cap | Sentence-final | Sentence-final among drafts off the cap |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint 250 | unavailable | 6 / 24, inferred | 13 / 24 | 13 / 18 |
| Original DPO | unavailable | 7 / 24, inferred | 10 / 24 | 9 / 17 |
| Replay step 12 | unavailable | 7 / 24 | 7 / 24 | 6 / 17 |
| Replay step 24 | unavailable | 9 / 24 | 8 / 24 | 8 / 15 |
| Dataset A step 12 | unavailable | 10 / 24 | 8 / 24 | 7 / 14 |
| Dataset A step 24 | unavailable | 8 / 24 | 6 / 24 | 5 / 16 |
| Dataset B step 12 | unavailable | 6 / 24 | 5 / 24 | 5 / 18 |
| Dataset B step 24 | unavailable | 6 / 24 | 4 / 24 | 4 / 18 |
| Content-matched step 12 | 21 / 24 | 3 / 24 | 9 / 24 | 9 / 21 |
| Content-matched step 24 | 20 / 24 | 4 / 24 | 8 / 24 | 8 / 20 |

The content-matched step-24 run stopped on an end-of-sequence token for 20 drafts and on the token cap for 4. Only 8 of the 24 drafts are sentence-final. Twelve of the end-of-sequence stops are not sentence-final. Ending the token sequence is not the same event as ending the article.

The same gap appears in the training pairs. Four of the twelve chosen articles are truncated at 896 tokens, and those supervised spans do not contain the end-of-sequence token. The other eight do. Only two of the twelve supervised chosen spans are themselves sentence-final, so six chosen sequences supervise an end-of-sequence token after text that does not end a sentence. All twelve paraphrases are sentence-final and, because none was truncated, all twelve rejected training sequences include the end-of-sequence token. Those are the sequences whose likelihood the update reduces.

Off the token cap, checkpoint 250 still finishes a sentence more often than any DPO arm in this table. The cap does not by itself explain the lower completion rate. Decoding and the loss were not changed to chase that rate.
