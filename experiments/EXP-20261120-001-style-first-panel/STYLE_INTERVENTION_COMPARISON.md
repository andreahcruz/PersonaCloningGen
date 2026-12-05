# Style intervention comparison

Checkpoint 250 only. Hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Retrieval off. Eight validation-family development blogs in `FROZEN_PANEL.jsonl`. Conditions A, B, C, D, and F. Condition E was not generated: the exemplar selector returned one train essay for every title, and its style-cosine advantage over a random off-topic essay included zero.

Decoding was held fixed: temperature 0.7, top_p 0.9, repetition penalty 1.15, 768 new tokens, window 4096. One seed per topic, shared across conditions, starting at 20261120. This is a controlled comparison under a token cap. Four of the eight condition-A drafts stopped on length. It is not a production-length article.

The October evaluator was imported and not edited. Contrasts are the condition minus A. Lower is closer for style, perspective, character 4-gram distance, and rhetorical L1. The registered gate in `metrics/development_contrasts.json` requires an October style mean of −0.05 or lower, a 95% interval entirely below zero, a first-200-word style delta below +0.05, topic Jaccard not down by more than 0.05, and at most one draft with a 12-word copy of its prompt. n=8. Intervals are wide. No combined score was computed. A second scorer, `config/score_panel.py`, used the same October function and selected nothing either. The intervals below are from `development_contrasts.json`.

## Development result

Condition A’s own October style on these eight titles averaged 0.549 (range 0.477 to 0.732).

| Condition | October style | First 200 words | Perspective | Character 4-gram | Topic Jaccard | Words |
| --- | --- | --- | --- | --- | --- | --- |
| B compact persona | +0.037 [−0.074, +0.137] | +0.022 [−0.053, +0.093] | −0.086 [−0.256, +0.074] | +0.012 [−0.022, +0.052] | +0.001 [−0.004, +0.007] | −63 [−117, −13] |
| C flexible format | +0.055 [−0.024, +0.135] | +0.083 [−0.015, +0.177] | −0.034 [−0.242, +0.168] | −0.017 [−0.056, +0.021] | −0.002 [−0.006, +0.002] | +46 [−59, +147] |
| D style habits | **+0.101 [+0.026, +0.173]** | **+0.134 [+0.030, +0.239]** | +0.025 [−0.219, +0.284] | −0.017 [−0.049, +0.020] | **−0.004 [−0.008, −0.001]** | **+90 [+8, +171]** |
| F critique and revise | **+0.768 [+0.042, +1.840]** | **+0.816 [+0.031, +1.872]** | **+0.410 [+0.048, +0.993]** | **+0.068 [+0.004, +0.171]** | −0.004 [−0.010, +0.001] | **−107 [−227, −12]** |

Bold intervals exclude zero. Positive style numbers are farther from the October train profile than A.

No condition passed the gate. `metrics/confirm_plan.json` is `run: false`. The confirmation eight were not generated.

## What each condition did

B and C do not show a style gain. Their October intervals include zero, and the point estimates are slightly worse than A. B made the drafts shorter. Its perspective point estimate moved closer, and that interval also includes zero. C’s first-200-word point estimate is worse, and that interval includes zero. The registered copy check found one B draft and no C draft with a 12-word span of the added prompt.

D is a loss on the frozen October metric. Full-draft style and the first 200 words both moved away, and both intervals exclude zero. Title overlap fell by a small amount whose interval excludes zero. The character 4-gram moved slightly closer, and that interval includes zero, so the complementary verifier does not confirm the October loss and does not show a gain either. The habit lines were the five measured rates in `config/frozen_prompts.json` (contractions, second person, questions, contrast cues, sentence length). Putting those rates in the prompt did not pull the draft toward the author profile.

F is not a usable revision. Four of eight revisions were byte-identical to A (`blog:52`, `blog:3285`, `blog:2654`, `blog:2243`). The mean is carried by the drafts that changed. `blog:2508` became a 52-word answer to a different question and scored 4.812. `blog:1846` left the SLA title and answered a cold-email question in 131 words. `blog:1203` was rewritten in a more generic advisory voice and moved +1.523. Perspective and the character 4-gram agree with October that F is farther away. The interval is wide because most revisions did nothing and two became short. The registered copy count is 5 of 8 because the revision instruction contains the condition-A draft, so an unchanged draft shares that draft with its own prompt.

Per-topic October style, condition minus A:

| Topic | A | B | C | D | F |
| --- | ---: | ---: | ---: | ---: | ---: |
| blog:1203 | 0.732 | −0.284 | −0.139 | −0.096 | +1.523 |
| blog:1213 | 0.512 | +0.169 | −0.065 | +0.195 | +0.000 |
| blog:1846 | 0.626 | −0.021 | +0.040 | −0.001 | +0.333 |
| blog:2243 | 0.485 | +0.234 | +0.188 | +0.187 | +0.000 |
| blog:2508 | 0.523 | +0.114 | +0.148 | +0.097 | +4.289 |
| blog:2654 | 0.477 | +0.125 | +0.217 | +0.069 | +0.000 |
| blog:3285 | 0.508 | +0.029 | +0.064 | +0.103 | +0.000 |
| blog:52 | 0.527 | −0.066 | −0.010 | +0.257 | +0.000 |

## Does the complementary evaluation disagree with October style?

On this panel, at the pre-registered mean gate, no. Nothing that October called a gain exists to disagree with. Where October called a loss and the interval excluded zero (D and F), the first-200-word style agreed. The character 4-gram agreed on F and was inconclusive on D.

The disagreement that matters was measured earlier, on held-out articles rather than on these prompt variants. `EVALUATION_CALIBRATION.md` is that result. Sentence shuffle is invisible to October style and visible to adjacent-sentence overlap. A topic swap is invisible to October style and visible to title-word Jaccard. Saved checkpoint-250 drafts can sit closer to the train centroid than the authentic article on full-draft October style while losing on topic overlap and local coherence. Those three disagreements stand. They are why a lower October score is not, by itself, a reason to promote a draft.

Within the 40 new drafts, a few pairs with an October gap larger than 0.05 disagreed with another component: D disagreed with the character n-gram on 2 of 7 such pairs and with rhetorical L1 on 4 of 7. That is pair-level noise at n=8, not a selected winner.

## What was not selected

No prompt from this panel replaces A. Confirmation was withheld because the development gate failed. The untouched blog test was not read as generation text. No adapter was trained or promoted.
