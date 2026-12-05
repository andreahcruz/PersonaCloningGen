# Development results

Title-only prompts. 24 validation topics, 12 Dear SaaStr and 12 conventional. Three generators: checkpoint 250, Arm A step 115, Arm B step 115. Differences are the candidate minus checkpoint 250. Lower style and perspective are closer. The writing-quality judge was not run, so coherence, fluency, and the other writing dimensions are unavailable.

Checkpoint 250’s own October style on these 24 titles averaged 0.622. Mean length was 714 words. Arm A averaged 755 words. Arm B averaged 560 words and stopped on an end-of-sequence token on all 24 drafts.

| Contrast | October style | First 200 words | Perspective | Topic coverage |
| --- | --- | --- | --- | --- |
| Arm A | +0.017 [−0.067, +0.093] | **+0.060 [+0.007, +0.111]** | +0.041 [−0.052, +0.140] | **+0.063 [+0.014, +0.119]** |
| Arm B | −0.013 [−0.103, +0.071] | +0.038 [−0.025, +0.102] | **+0.141 [+0.032, +0.256]** | −0.018 [−0.081, +0.037] |
| Arm B minus Arm A | −0.030 [−0.097, +0.039] | −0.010 [−0.063, +0.040] | +0.100 [−0.014, +0.218] | **−0.081 [−0.150, −0.017]** |

Bold intervals exclude zero. First-400-word style was scored only when a draft had 400 words: 16 pairs for Arm A (+0.013 [−0.092, +0.142]) and 11 pairs for Arm B (−0.083 [−0.205, +0.023]). Those intervals include zero.

Neither arm improves October style by 0.05 with an interval below zero. Arm B’s perspective is worse, and that interval excludes zero. Arm A’s first-200-word style is worse, and that interval excludes zero. Sentence-final rate and citation rate do not move by the pre-registered guardrail amounts. Source 8-gram overlap with the held-out article does not rise.

By stratum, n=12. Arm A’s Dear SaaStr style is worse (+0.112 [+0.049, +0.176]). Its conventional style interval includes zero. Arm B’s Dear SaaStr topic coverage falls (−0.086 [−0.173, −0.012]) and its Dear SaaStr perspective is worse (+0.170 [+0.061, +0.268]). The conventional intervals include zero.

The development gate in `MODEL_SELECTION.md` fails for both final checkpoints. Confirmation was not generated.
