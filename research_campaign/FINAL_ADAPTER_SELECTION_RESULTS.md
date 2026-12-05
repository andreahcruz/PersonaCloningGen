# Independent selection results

Date 2026-11-30. Experiment `EXP-20261129-002-independent-adapter-selection`. The panel is 64 new public families, two seeds each, 512 drafts. Generation took 17.16 hours. Families are the units. The two seeds are averaged before the paired difference. Bootstrap seed 298. Lower is closer for style and perspective. An interval containing zero is unresolved. The 376 reserved families were not generated. The Qwen judge was not used.

Draft-level means:

| Arm | Style | Perspective | Words | Cap | End of turn | High-confidence incomplete | Citations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250 | 0.6158 | 0.3956 | 1069 | 41/128 | 87/128 | 14/128 | 0.180 |
| Original 12-pair DPO | 0.5830 | 0.3633 | 1255 | 67/128 | 61/128 | 17/128 | 0.203 |
| Full-blog pass 1 | 0.5855 | 0.3956 | 1208 | 68/128 | 60/128 | 14/128 | 0.148 |
| Multitask pass 2 | 0.5661 | 0.3948 | 1161 | 63/128 | 65/128 | 23/128 | 0.266 |

Mean absolute seed-to-seed gaps are about 0.08 to 0.10 for style and 0.14 to 0.17 for perspective. Source-overlap means are 0.

## Versus checkpoint 250

Original DPO: style −0.0328 [−0.0586, −0.0090]. Perspective −0.0323 [−0.0710, +0.0078]. Words +186 [+110, +261]. Token cap +0.203 [+0.101, +0.305]. Incomplete endings +0.023 [−0.055, +0.109]. Citations include zero. New digits +5.5 [+3.0, +8.2].

Full-blog pass 1: style −0.0303 [−0.0548, −0.0083]. Perspective −0.0000 [−0.0386, +0.0394]. First-200 style −0.0449 [−0.0704, −0.0204]. First-400 style −0.0383 [−0.0611, −0.0162]. Words +138 [+58, +220]. Token cap +0.211 [+0.102, +0.328]. Sentence-final rate −0.133 [−0.242, −0.023]. Incomplete endings include zero.

Multitask pass 2: style −0.0496 [−0.0746, −0.0256]. Perspective −0.0008 [−0.0487, +0.0468]. First-200 style −0.0372 [−0.0627, −0.0116]. First-400 style −0.0599 [−0.0848, −0.0352]. Words +92 [+1, +178]. Token cap +0.172 [+0.047, +0.289]. Citations +0.086 [+0.008, +0.164]. New digits +9.4 [+6.1, +12.7]. Sentence-final rate −0.156 [−0.281, −0.031]. Incomplete endings +0.070 [−0.016, +0.156].

Topic coverage and repetition versus checkpoint 250 include zero for all three alternatives.

## Among the three alternatives

Original DPO minus full-blog pass 1 includes zero on both primary metrics. Original DPO minus multitask pass 2 also includes zero on both. Full-blog pass 1 minus multitask pass 2 is style +0.0193 [+0.0003, +0.0386], so multitask pass 2 is closer on full style, and perspective includes zero. Full-blog pass 1 has fewer citation artifacts than multitask pass 2: −0.117 [−0.203, −0.031].

The frozen ending classes, out of 128 drafts: checkpoint 250 has 14 high-confidence incomplete endings, the original adapter 17, full-blog pass 1 has 14, and multitask pass 2 has 23. Most of those are dangling function words, unclosed quotes, or dangling punctuation. Abstentions are the largest class for every arm. A token-cap stop is not counted as a mid-sentence cut unless the ending rules flag it.
