# Inference pilot

Checkpoint 250 stayed the model. The frozen October panel was not regenerated and was not used to choose a prompt. Four development questions from `EXP-20261108-003`, `dev_candidate_001` through `dev_candidate_004`, were used. None of those question strings is a frozen gold topic.

The baseline is the existing one-line contract and the existing ceilings: 768 blog tokens and 320 LinkedIn tokens. Two variations were locked in advance.

- Complete-post: the same line plus "Write the whole post and end on a complete sentence." Ceilings unchanged.
- LinkedIn ceiling: the baseline line with `max_new_tokens` 200, near the 149-word authentic LinkedIn median. The blog ceiling was not lowered. Authentic blog posts are longer than 768 tokens, so a lower blog ceiling would add mid-sentence cuts.

Twenty generations. Retrieval off. Existing style distance and the existing sentence-final gate. n=4 per cell, so these are development observations, not a replacement for the October intervals.

| Condition | Medium | Style distance | Sentence-final | Mean words | EOS / length |
|---|---|---:|---:|---:|---|
| Baseline | Blog | 0.607 | 0.75 | 488 | 2 / 2 |
| Complete sentence | Blog | 0.610 | 0.00 | 484 | 3 / 1 |
| Baseline | LinkedIn | 0.679 | 0.75 | 139 | 4 / 0 |
| Complete sentence | LinkedIn | 0.704 | 0.25 | 144 | 3 / 1 |
| 200-token ceiling | LinkedIn | 0.752 | 0.00 | 131 | 1 / 3 |

On this development set, checkpoint 250 already ended LinkedIn on EOS inside the 320-token ceiling, at 139 words, close to the authentic median. The added sentence did not raise the sentence-final rate. Several of those LinkedIn answers collapsed into a hashtag or link ending (`#SaaStr`, `buff.ly`, `#CEOlife`). The 200-token ceiling cut 3 of 4 posts mid-sentence and moved style distance from 0.679 to 0.752.

Blog length stayed near 480–490 words. The added sentence kept the style distance flat and dropped the sentence-final rate from 0.75 to 0. Several EOS endings were parenthetical source notes, which the sentence gate does not count as finished.

No task-adherence rescore was run. The development questions are not the frozen task schema, and the pilot was not used to fit the October metrics.

The two tested variations are not supported. The October failure mode for checkpoint 250 is different from this development sample: on the frozen LinkedIn panel it hit the length ceiling 26 of 30 times. A later check could trim an already generated draft back to its last sentence boundary under the unchanged prompt and ceiling. That check was not run here.
