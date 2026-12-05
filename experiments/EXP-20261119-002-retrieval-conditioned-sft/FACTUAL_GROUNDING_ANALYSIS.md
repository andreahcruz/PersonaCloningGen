# Factual grounding

These counts are lexical. A money string is “unsupported” when it does not appear in the prompt or, under P2, in the four notes. The held-out article was not treated as support. A string in the notes is not a checked fact, and a string absent from the notes is not a verified hallucination. Hypothetical money is a money match whose prior 120 characters contain suppose, imagine, let’s say, for example, or say. The per-1,000-word rate subtracts those matches. The raw count does not.

Confirmation, Arm B minus Arm A under P2, n=48:

- Unsupported money count: +6.146 [+1.354, +13.563].
- Unsupported money per 1,000 words: +4.297 [+0.285, +9.148].
- Dear SaaStr count: +1.750 [+0.333, +3.125]. Conventional count: +10.542 [+1.292, +24.500].
- The per-1,000 rate includes zero inside each stratum and excludes zero when the strata are pooled.

Mean raw counts under P2 are 3.08 for Arm A, 9.23 for Arm B, and 5.67 for checkpoint 250. Hypothetical money is a small part of that gap: 0.13 per Arm A draft (3 drafts), 0.52 per Arm B draft (11 drafts), and 0.08 per checkpoint-250 draft (3 drafts).

From P1 to P2, Arm A’s unsupported count falls by 3.292 [1.562, 5.333]. Arm B’s matching change is +1.562 [−2.958, +8.188]. Notes at inference reduce Arm A’s unmatched money strings. They do not reduce Arm B’s. With notes absent, Arm B minus checkpoint 250 on the raw count is +1.854 [−0.729, +5.188], so the confirmation set does not show a retrieval-off increase.

Development agreed on the primary money direction: +4.083 [+0.750, +7.875] counts and +4.481 [+0.177, +9.270] per 1,000 words.

The training notes themselves were a weak reconstruction of the articles. Of 842 visits with a money string or percent, 57.7% had at least one of those strings in the notes, and the average share of the target strings found in the notes was 16.1%. The loss still asked for numbers the notes did not contain. Arm B could fit that loss without using the notes, and the flat loss curves say the notes did not change the fit.
