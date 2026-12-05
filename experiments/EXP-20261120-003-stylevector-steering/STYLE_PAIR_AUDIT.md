# Style-pair audit

There is no existing neutral-rewrite pipeline in `host_finetune`. The negative text is a new greedy generation from the local base Llama 3.1 8B Instruct. The prompt is `Write a blog post about: {title}`. It does not name Jason Lemkin.

## Sources

24 train-owned complete articles, one document per family. Eight Dear SaaStr and sixteen conventional, stepped across the training-manifest order. Articles shorter than 120 words were skipped. EchoSign or Adobe in the title or the first 200 words was capped at two; the stepped sample contains none. Validation and test families were not used.

## Retention

| Check | Result |
| --- | --- |
| Candidates | 24 |
| Retained | 21 |
| Too short | 0 |
| Neutral opens “Dear SaaStr” | 0 |
| Shared 12-gram with the authentic article | 3 |
| Neutral misses the title | 0 |
| Mean matched length | 345.5 words |
| Retained Dear SaaStr / conventional | 5 / 16 |
| Human review | No |

The three drops are `blog:2091`, `blog:484`, and `blog:633`, all Dear SaaStr. The predeclared floor was 12, so extraction continued.

Both sides of a retained pair are cut to the same word count, the minimum of the two texts and 400. The paper used the full strings. The cap is there so the last token is not just a length difference.

A spot check of three retained pairs shows the neutral text staying on the title in generic blog prose, while the authentic text keeps the author’s specifics (for example HappyFox headcount and ARR). One retained conventional row, `blog:1779`, has a Dear SaaStr question inside the body even though the title does not start with “Dear SaaStr.” The pair is still the same title, but the content match is looser than a question answered twice. The audit is automatic plus that spot check. It is not a human approval of all 21 pairs.
