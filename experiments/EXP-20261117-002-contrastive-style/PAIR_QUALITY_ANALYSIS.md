# Pair quality

One hundred fifty passages were rewritten with local `qwen2.5:14b` (Qwen2 family, 14.8B, local tag modified 2026-07-28). Temperature was 0.3 and top_p was 0.9. Each row records its own seed. The first pass wrote 150 rewrites. Twenty-one rows received one correction aimed at restoring numbers. Generation time across all 171 calls was 424.7 seconds. Authentic text was not edited.

The frozen checks in `config/gates.json` and `config/pair_checks.py` label the latest rewrite for each passage:

| Label | Pairs |
| --- | ---: |
| SUITABLE_CANDIDATE | 15 |
| QUESTIONABLE | 104 |
| UNSUITABLE | 31 |

By format, the suitable rows are 5 blog, 2 LinkedIn, and 8 X. Eleven of the suitable rows are in the training families and 4 are in the held-out families. LinkedIn has no suitable training row.

Length matching mostly worked. The median word ratio is 1.00, the 10th percentile is 0.85, and the 90th is 1.21. The mean absolute word gap is 11.6 words. One hundred forty-three rewrites end on a sentence. Thirteen rewrites contain a number string that the authentic passage does not.

The pairs fall short of a style contrast for two measured reasons:

- The mean longest shared word run is 10.8. The suitable band stops at 10, and a run of 18 or more is unsuitable. Many rewrites keep a stretch of the original wording, so the style change is incomplete.
- Ninety-seven pairs miss the entity overlap floor. That check is a capitalized-span heuristic, not a named-entity tagger. It is sensitive to ordinary sentence capitals. It was not relaxed after the results were seen.

Number mismatches account for 27 pairs outside the suitable band, word-ratio misses for 14, unfinished rewrites for 7, and negation-count misses for 5. A pair can miss more than one check.

Fifteen suitable pairs is below the frozen training minimum of 60, and 4 held-out suitable pairs is below the minimum of 12. The discriminator was not trained. No second rewriter was run. Checkpoint-250 drafts were not reranked.

These labels are automated. They are not human judgments that a rewrite preserved the author's meaning or removed the author's voice.
