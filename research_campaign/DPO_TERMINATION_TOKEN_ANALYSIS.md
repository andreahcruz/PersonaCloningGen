# Termination tokens

The supervised stop token and the end-of-turn token are the same token, `<|eot_id|>` 128009. There is no second end-of-turn event in this trainer. `<|end_of_text|>` does not participate in the loss. Padding does not participate. On a truncated chosen article the appended stop token is sliced off, so the loss covers only content tokens from the kept prefix.

On the development generations, empty outputs are zero in every arm. A separate end-of-turn flag does not exist. For the content-matched drafts, the recorded end-of-sequence stop is this same end-of-turn token. Older arms did not store that flag. Their token-cap counts are inferred when `generated_tokens` is at least 2,008. That inference matches the explicit flag wherever both exist.

| Arm | End-of-turn / end-of-sequence | Token cap | Sentence-final | Sentence-final, at least 200 words, and off the cap |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint 250 | unavailable | 6 / 24 | 13 / 24 | 12 / 24 |
| Original DPO | unavailable | 7 / 24 | 10 / 24 | 9 / 24 |
| Replay step 12 | unavailable | 7 / 24 | 7 / 24 | 6 / 24 |
| Replay step 24 | unavailable | 9 / 24 | 8 / 24 | 7 / 24 |
| Dataset A step 24 | unavailable | 8 / 24 | 6 / 24 | 5 / 24 |
| Dataset B step 24 | unavailable | 6 / 24 | 4 / 24 | 4 / 24 |
| Content-matched step 12 | 21 / 24 | 3 / 24 | 9 / 24 | 8 / 24 |
| Content-matched step 24 | 20 / 24 | 4 / 24 | 8 / 24 | 7 / 24 |

The last column is a proxy for a substantive ending. It is not a reading of whether the draft made its argument. Twelve of the content-matched step-24 end-of-turn stops are not sentence-final.

The October style distance is a mean absolute z-score against reference blogs whose mean sentence length is 12.7 words. A draft with no sentence punctuation becomes one long sentence and moves away from that reference. Cutting the 24 checkpoint-250 development drafts in half, and removing a trailing sentence mark when the cut created one, made the score closer on 12 of 24 drafts. The mean change was −0.004. This probe does not show a reliable reward for incompleteness. A draft that uses many short punctuated sentences can still move toward the reference sentence length. The evaluator was not changed.
