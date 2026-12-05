# Independent architecture comparison

Arms A–L are the arms registered in `CANONICAL_ARCHITECTURE_REGISTRY.json` for EXP-20261203-001. They are not the letter codes from the December tournament.

| Arm | Generator | Added context | Intended cells | Saved | Missing retrieval |
| --- | --- | --- | --- | --- | --- |
| A | Base | none | 90 | 90 | 0 |
| B | Pass 2 | none | 90 | 90 | 0 |
| C | Step 735 | none | 90 | 90 | 0 |
| D | Pass 2 | shared dense note | 30 | 28 | 2 |
| E | Step 735 | same dense note | 30 | 28 | 2 |
| F | Base | mapped persona profile | 30 | 30 | 0 |
| G | Base | same dense note | 30 | 28 | 2 |
| H | Base | LightRAG catalog note | 30 | 17 | 13 |
| I | Base | PersonaRAG rewrite and rerank | 30 | 30 | 0 |
| J | Routed model | LightRAG catalog note | 30 | 17 | 13 |
| K | Routed model | profile and medium guidance | 30 | 30 | 0 |
| L | Routed model | guidance, style example, dense, LightRAG | 30 | 17 | 13 |

The routed model is pass 2 on blogs and step 735 on X and LinkedIn. The two dense misses are `x-2987708` and `linkedin-2987805`. LightRAG missed all 10 architecture-subset blogs, plus `x-2987706`, `x-2987708`, and `linkedin-2987805`. A missing note was not generated.

## Writing on the saved cells

No-context rates are in `INDEPENDENT_MODEL_COMPARISON.md`. On the smaller arms, joint success was:

- Pass 2 plus dense: blogs 5/10, X 0/9, LinkedIn 0/9.
- Step 735 plus dense: blogs 2/10, X 7/9, LinkedIn 4/9.
- Base plus profile: blogs 6/10, X 0/10, LinkedIn 3/10.
- Base plus dense: blogs 6/10, X 0/9, LinkedIn 4/9.
- Base plus LightRAG: blogs not generated, X 0/8, LinkedIn 0/9.
- Base plus PersonaRAG: blogs 4/10, X 0/10, LinkedIn 4/10.
- Step 735 plus LightRAG: X 8/8, LinkedIn 2/9. No blog rows, because routed blogs are pass 2 and those notes were missing.
- Step 735 plus profile and guidance: X 9/10, LinkedIn 7/10.
- Step 735 plus the compact stack: X 8/8, LinkedIn 5/9.
- Pass 2 plus profile and guidance: blogs 3/10. The pass 2 LightRAG and stack blog cells were all missing.

Mean generation time did not fall when context was added. Pass 2 blogs stayed above two minutes, and one dense blog used 3,937 generated tokens because the note reduced the remaining budget inside the 4,096-token total.

## Paired comparisons on shared requests

These tests are exploratory. They are outside the six confirmatory joint tests.

Dense versus the same generator’s no-context drafts:

- Base, blogs, n=10: joint 7 versus 6, p=1.0.
- Base, X, n=9: joint 0 versus 0.
- Base, LinkedIn, n=9: joint 0 versus 4, p=0.125. The no-context drafts in this first-nine slice were unfinished; dense finished four. That is a small, nonsignificant movement.
- Pass 2, blogs, n=10: joint 4 versus 5, p=1.0. Finished moved from 5 to 7, p=0.69.
- Pass 2, X, n=9: finished 5 versus 0, p=0.0625. Joint 2 versus 0.
- Pass 2, LinkedIn, n=9: joint 2 versus 0, p=0.5.
- Step 735, blogs, n=10: joint 5 versus 2, p=0.45.
- Step 735, X, n=9: joint 7 versus 7, p=1.0.
- Step 735, LinkedIn, n=9: joint 6 versus 4, p=0.625.

The generators do not respond the same way. Base X stays over 280 characters with or without a note. Pass 2 X, which sometimes finishes without a note, finished none of the nine dense X drafts. Step 735 X stays short and finished either way. Those adapters also differ in training data and objective, so the pattern is not evidence that context training by itself caused the difference.

PersonaRAG versus dense, both on the base model: blog joint 6/10 versus 4/10, p=0.5. X joint is 0 on both. LinkedIn joint on the nine shared requests is 4 versus 3, p=1.0. The implemented PersonaRAG path is a query rewrite plus a vocabulary rerank. It is not the published agent loop.

The compact stack versus step 735 alone, on requests where the stack note existed: X joint 6/8 versus 8/8, p=0.5; LinkedIn joint 6/9 versus 5/9, p=1.0. Fitting inside the prompt is not the same as using the note. Eight-word overlap with the supplied note occurred in 2 of 10 pass 2 dense blogs, 1 base LightRAG X draft, and 1 base PersonaRAG LinkedIn draft. A draft-by-draft used, ignored, or contradicted code was not assigned.

The full pipeline does not show a joint-success gain large enough to justify the extra components on this sample. LightRAG’s practical limit is earlier: the stored catalog returned no blog note, so the routed blog stack was never generated.
