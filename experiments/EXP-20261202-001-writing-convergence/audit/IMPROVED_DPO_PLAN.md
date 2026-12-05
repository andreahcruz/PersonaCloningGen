# Improved DPO plan

Build the new pairs from the coverage curriculum only. Do not use reserved evaluation text or the development-screen drafts as chosen answers. Do not use a Qwen judge. The chosen side is the authentic training text. The rejected side is a controlled corruption of that same text, under the same prompt.

The current 579-step run has 80 LinkedIn pairs, all of them fragments, 19 topic-conditioned X pairs, and no opening or continuation pairs. Figure pairs are the only context pairs, and they already put the figures in the prompt. Keep that rule.

## Proposed pair budget

| Pair | Count | Chosen | Rejected | Length control |
| --- | ---: | --- | --- | --- |
| Blog unfinished | 120 | full post | 35% cut | chosen is longer |
| Blog repetitive | 80 | full post | repeated paragraph | similar intent |
| Blog topic drift | 80 | full post | the same length of text with the subject swapped for a neighboring SaaS subject | word counts within 15% |
| Opening stopped early | 40 | opening | opening cut mid-sentence | chosen is longer |
| X overlong | 120 | authentic post | the post repeated past 280 characters | chosen is shorter, on purpose |
| X topic drift | 80 | authentic topic post | another authentic post of similar length from a different topic, same instruction | word counts within 15% |
| LinkedIn unfinished | 60 | full post | 35% cut | chosen is longer |
| LinkedIn overlong | 60 | full post | the post repeated until it is well past a developed LinkedIn length | chosen is the medium length |
| LinkedIn topic drift | 60 | authentic topic post | similar-length post from another topic | word counts within 15% |
| Figures, realization rows only | 40 | text using the supplied figures | the same text with the figures changed | same length, figures present in the prompt |

About 740 pairs. Blog about 320, X about 200, LinkedIn about 180, openings 40. Topic-conditioned pairs are the drift rows plus any unfinished row whose source already has a topic instruction. Context pairs are the 40 figure pairs only.

Interleave by corruption in a fixed cycle so each type appears throughout the constant 5e-7 run. One visit each. Beta 0.1. Reference policy is the SFT checkpoint that DPO starts from, computed before the update. Start from the interleaved SFT checkpoint if that run exists, otherwise do not stack another DPO on step 579 until the order experiment has a result.

Expected training time is about 40 to 70 minutes, scaling from the measured 1,936 seconds for 579 pairs. Screen the same four prompts after training. LinkedIn success on that screen is a finished post on the requested topic at a developed length, not the shortest finished post.

Preference pairs teach a comparison. They do not add a retrieval or LightRAG capability the supervised curriculum does not have. Figure pairs remain the grounded set. Ordinary author-text pairs remain author-content preservation.
