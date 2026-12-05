# Masking feasibility audit

The proposed rule excluded any retrieved passage that shares an 8-word sequence with the target, then masked target tokens inside any remaining 12-word sequence shared with the notes. Both counts use the same word definition, `[A-Za-z0-9']+`, lowercased. Supervised tokens are the pinned Llama 3.1 tokenizer count of the authentic article plus the end-of-turn token.

On the 960 frozen visits:

| Quantity | Value |
| --- | --- |
| Supervised target tokens | 1,101,140 |
| Tokens inside a shared 12-word span after the 8-word filter | 0 |
| Share of the loss | 0.0% |
| Examples with any remaining shared 12-word span | 0 of 960 |
| 12-word overlaps seen in hits before the 8-word filter | 2,678 |

The mask is empty because every 12-word span contains 8-word spans. A passage that could be masked has already been removed. Before that filter, overlaps exist, so the zero is caused by the exclusion and not by a lack of repeated phrasing in the corpus.

The two arms would have had identical labels and identical gradients. That experiment is rejected and was not trained.
