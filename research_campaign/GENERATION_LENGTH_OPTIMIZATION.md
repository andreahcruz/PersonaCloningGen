# Generation length

The subset is diagnostic. It was chosen from stored development drafts because those drafts were short, long, capped, incomplete, Dear SaaStr, or conventional. It is not an unbiased estimate of the 24-title panel.

The output ceiling is 4,096. The 8,192 and 16,384 probes are in the capacity audit and were not used for these drafts. Seeds are the development topic seeds. Temperature 0.7, top-p 0.9, repetition penalty 1.15.

## Prefix equivalence

Two matched runs compared token ids.

| Title | 2,008-token run | 4,096-token run | First tokens match |
|---|---|---|---|
| development:06 | 473, natural EOS | 473, natural EOS | yes |
| development:08 | 2,008, length cap | 3,209, natural EOS | yes, through token 2,008 |

All 12 new drafts also start with the stored 2,008-token text from the same seed and adapter. Nine are identical because they already stopped before 2,008. The prefix property held on this loader, so the longer run is the shorter run plus a continuation.

## What the extra room changed

Three stored drafts had hit 2,008. At 4,096:

| Title | Old stop | New stop | Words | Full style, old to new | Perspective, old to new |
|---|---|---|---:|---|---|
| development:08 | cap | EOS at 3,209 | 1,514 to 2,423 | 0.476 to 0.510 | 0.190 to 0.241 |
| development:13 | cap | still capped at 4,096 | 1,523 to 3,040 | 0.477 to 0.483 | 0.185 to 0.211 |
| development:23 | cap | EOS at 2,803 | 1,436 to 2,014 | 0.617 to 0.621 | 0.336 to 0.355 |

Two of the three interrupted drafts reached a natural EOS. One still hits the ceiling. Full-article style and perspective moved slightly farther on all three. Extra length completed more of the draft and did not move the style score closer. First-200 and first-400 scores are unchanged for these three because the added text is past 400 words.

The three high-confidence incomplete endings in this subset, development:09, development:10, and development:22, were already natural stops under 2,008. The higher ceiling reproduced those endings. Their incomplete flags are not a token-cap problem.

## Diagnostic means at 4,096

Twelve drafts, one seed each. Eleven ended on EOS and one hit 4,096. Mean full style 0.538, first-200 0.678, first-400 0.564, perspective 0.478, topic coverage 0.790, repetition 0.0004, words 1,190, generated tokens 1,607, seconds 99.0. Three high-confidence incomplete endings. Two drafts contain a citation artifact. No runaway repetition.

## Frozen ceiling

4,096 new tokens is the operational ceiling. It lets the previously capped development drafts continue, it matches the shorter budget whenever the model stops early, and it stayed inside the reliable memory region. 8,192 was not adopted. One diagnostic draft still stops on the 4,096 cap, so this ceiling is practical rather than a guarantee that every article ends on its own.
