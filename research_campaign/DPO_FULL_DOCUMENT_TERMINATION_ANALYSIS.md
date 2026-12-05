# Termination

Teacher-forced end-of-turn log probabilities were measured on the same token contexts for checkpoint 250, the original DPO adapter, optimized 896 step 24, and full-document step 24. The score is the log probability of `<|eot_id|>` at one hidden state, projected through the LM head. A lower number is a smaller probability. Neither direction is treated as success by itself.

Contexts:

- The stored ending of each of the 12 authentic chosen articles, with no extra stop token appended.
- The first sentence boundary after 20 answer tokens, where the alternative is the true next token.
- The final prefix of eight checkpoint-250 development drafts that are not sentence-final: `development:01`, `04`, `05`, `07`, `09`, `11`, `15`, and `17`.

Four of the twelve stored articles pass the sentence-final rule. Eight do not. Those eight include stylistic closers that were already supervised at 896 tokens. `blog:236` and `blog:2189`, two of the articles the short arm truncated, do pass the sentence-final rule at their real endings.

## Endings versus middles

| Adapter | Ending, 4 sentence-final articles | Ending, 8 other articles | Interior end-of-turn | True next token at that interior | Incomplete draft prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | −0.77 | −1.24 | −10.95 | −3.56 | −10.90 |
| Original DPO | −1.06 | −1.86 | −12.88 | −3.34 | −11.15 |
| Optimized 896 step 24 | −1.07 | −1.87 | −12.88 | −3.35 | −11.14 |
| Full document step 24 | −1.11 | −1.85 | −12.91 | −3.32 | −11.13 |

Every DPO adapter lowers end-of-turn probability relative to checkpoint 250, at finished endings and in the middle. The interior probability falls by more. The gap between an authentic ending and an interior boundary stays large: about −1.6 versus −12.9 after DPO, and about −1.1 versus −11.0 at checkpoint 250. Incomplete draft prefixes sit with the interior boundaries, near −11, not with the authentic endings.

The four restored articles do not break that pattern. At `blog:236` the ending log probability is −0.249 at checkpoint 250, −0.324 on the short arm, and −0.349 on the full-document arm. At `blog:2189` the three figures are −0.137, −0.204, and −0.225. The short arm never supervised those endings. The full-document arm did. The probabilities match the short arm, not a newly calibrated stop.

## What generation actually did

| Arm | End-of-turn stop | Token cap | Sentence-final text | Sentence-final among non-cap drafts |
| --- | ---: | ---: | ---: | ---: |
| Checkpoint 250 | not stored | 6/24 | 13/24 | 13/18 |
| Original DPO | not stored | 7/24 | 10/24 | 9/17 |
| Optimized 896 step 24 | 16/24 | 8/24 | 8/24 | 8/16 |
| Full document step 24 | 19/24 | 5/24 | 9/24 | 9/19 |

Replay step 24, with stop reason inferred from the token count because the archived rows did not store it, stopped at the cap on 9 of 24 and was sentence-final on 8 of 24. An end-of-turn token often arrives before a sentence-final punctuation mark. Full-document step 24 has the most end-of-turn stops of the new arms and still only 9 sentence-final drafts. Fewer token-cap stops are not the same as more complete articles.

Restoring the authentic endings did not improve termination calibration. The full-document adapter assigns essentially the same end-of-turn probabilities as the short optimized adapter and the original DPO adapter. Checkpoint 250 already prefers a stop at a stored ending over a stop in the middle. DPO makes both probabilities smaller and does not tighten that contrast in favor of the restored articles.
