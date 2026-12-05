# Development evaluation

This is not an October rescore and not a new author-style metric. The frozen panel was not regenerated. Questions 001–004 were already used in EXP-20261116-004, so this pilot used 005–008. Those questions come from training sources. They are development material.

Raw checkpoint 250 versus the proposed processing:

| Check | Raw result | After optional length-stop trim |
| --- | --- | --- |
| Blog completion | 768-token ceiling: 1/4 EOS. 2,008-token ceiling: 4/4 EOS and sentence-final | No trim on the 2,008-token blogs. Two of the capped blogs lose an unfinished tail; sentence-final rate 0.25 to 0.75 |
| LinkedIn completion | 320: 2/4 EOS. 551: 3/4 EOS, one mid-list cap, and one EOS that ends on a link | Length-capped drafts can lose the unfinished tail. A natural link ending is left as generated |
| X completion | 91: 1/4 EOS. 160: 2/4 EOS | Trim raises the sentence-final rate and, on the short 91-token posts, moves style distance from 0.673 to 0.704 |
| Style | Existing voice distance. Finished blogs 0.678 versus capped blogs 0.567. Finished LinkedIn 0.597 versus capped 0.536 | Movement under 0.015 on the ceilings kept for production |
| Length | Finished blogs mean 620 tokens, under the 2,007-token p90 and under the 768 ceiling that was cutting them off. LinkedIn mean 331 tokens. X at 160 averages 129 tokens, above the corpus median of 40 and p95 of 90 | Trim removes a fragment, not a section |
| Coherence | Capped blogs and 91-token posts stop mid-sentence. The 2,008-token blogs end on a sentence, including the 1,191-token draft | The detector requires a plausible ending. It does not score whether the last sentence is a good conclusion |
| Task | Drafts stay on ownership, sales habits, a misleading representative, and shipping early. The word-overlap proxy is lower on the shorter finished drafts than on the capped drafts | Unchanged aside from the deleted tail |
| Runtime | One model load, then about 23 s per finished blog, 12 s per LinkedIn draft, and 4–5 s per X post. Wall time for 24 drafts was 352 s | Trim is instant relative to generation |

The processing that is supported is the length-stop trim under the production ceilings. It is not supported as a way to declare a draft narratively complete, and it is not applied to EOS text.
