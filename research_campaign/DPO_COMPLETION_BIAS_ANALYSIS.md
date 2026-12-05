# Completion bias

The probabilities below are teacher-forced on the original 12 prompts. Each context is the full article or rejection plus the end-of-turn token, not the 896-token cut. The same positions were scored for checkpoint 250, the original DPO adapter, replay step 24, content-matched step 24, and dataset A and B step 24. Values are mean changes in log probability from checkpoint 250. A lower end-of-turn log probability means the adapter is less willing to stop at that position.

Positions are the document end, the first interior sentence boundary, and an interior mid-sentence token. The document end is split by whether the text is sentence-final. The true next token at the document end is the end-of-turn token, so its change equals the end-of-turn change. Interior "true" is the token that actually continues the text. "In conclusion" is the first-token log probability of that phrase, not the probability of the whole phrase.

## Original adapter, chosen articles

| Position | n | End-of-turn | Period | True next token | "In conclusion" |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sentence-final ending | 4 | −0.29 | +0.17 | −0.29 | +0.30 |
| Other ending | 8 | −0.61 | +0.28 | −0.61 | +0.43 |
| Interior sentence boundary | 12 | −1.91 | +0.01 | +0.25 | +0.24 |
| Interior mid-sentence | 12 | −0.22 | +0.18 | −0.03 | +0.15 |

Mean content-token log probability across the 36 chosen and rejected strings fell by 0.15. Replay step 24 matches these signs and is within a few hundredths. Content-matched step 24 also lowers the end-of-turn token at every chosen position, including −0.32 at sentence-final endings and −1.53 at interior boundaries, and it raises the true continuation token at those boundaries by 0.67. Dataset A and B move in the same direction. Their interior-boundary end-of-turn drops are −2.10 and −2.05.

On the base rejections, the original adapter lowers the end-of-turn token by 1.23 at sentence-final endings and by 1.00 at other endings. The drop at interior boundaries is 1.49. The paraphrases, which are all sentence-final, drop by 0.47 at the end and by 1.56 at the interior boundary.

The change is not an increase in premature stopping on these contexts. End-of-turn probability falls where continuation is appropriate, and it also falls where stopping is appropriate. Period and conclusion-word probability rise at the endings. The effect is a broad suppression of the stop token, stronger in the middle of a document than at a finished ending. It is not explained by the summed rejected-sequence log probability, which mixes every token.

This does not measure the prefixes the adapters themselves generate. Content-matched step 24 still ends 20 of 24 development drafts on the stop token and only 8 of 24 on sentence punctuation. Those generated prefixes were not the contexts scored here.
