# Conventional blog results

Forty family-disjoint conventional titles. The style reference for this stratum is only 10 held-out conventional articles, the ones not used as prompts. That profile is thin. First-200-word distance is the fairer length match because the full drafts run long.

| | Checkpoint 250 | All-blog |
| --- | ---: | ---: |
| End of sequence | 30/40 | 35/40 |
| Sentence-final | 17/40 | 27/40 |
| Opens with "Dear SaaStr" | 6/40 | 8/40 |
| Mean words | 1,049 | 930 |
| Mean tokens | 1,374 | 1,234 |
| Full-draft style | 0.780 | 0.867 |
| First 200 words style | 1.211 | 1.157 |
| Perspective distance | 0.688 | 0.827 |
| Drafts with a citation artifact | 7/40 | 3/40 |
| Drafts sharing an 8-word span with the source article | 2/40 | 0/40 |

| Measure | Mean difference | 95% interval | p |
| --- | ---: | --- | ---: |
| Full-draft style | +0.087 | [−0.028, 0.238] | 0.23 |
| First 200 words | −0.052 | [−0.149, 0.038] | 0.30 |
| Perspective | +0.139 | [−0.000, 0.274] | 0.059 |
| Words | −119 | [−294, 52] | 0.18 |
| Sentence-final | +0.250 | [0.075, 0.425] | 0.022 |
| Source 8-word copies | −0.050 | [−0.125, 0.000] | 0.49 |

The one interval that excludes zero is sentence completion: the all-blog draft is sentence-final on 10 more of these 40 prompts. Full-draft style and perspective point the other way, and their intervals still reach zero. Eight all-blog drafts and six checkpoint drafts turn a conventional title into a Dear SaaStr answer.

The pre-specified event title "FREE Digital Day for 2021 Annual..." is one of those collapses. Both models write a Dear SaaStr event list and invent dates and venues. Checkpoint 250 stops at 1,080 words without a sentence ending and adds a citation artifact. The all-blog draft hits the 2,008-token ceiling at 974 words.

The first conventional prompt where checkpoint 250 hit the length limit and the all-blog draft did not, in prompt-id order, is "Gemini 3 Solves One of the Biggest Headaches With Vibe Coding...". Checkpoint 250 stops at 1,624 words on the length limit. The all-blog draft stops at 766 words on an end-of-sequence token and a sentence. Neither result is a reason to prefer one adapter on style.
