# Screening results

12 validation topics, four predeclared strengths, both models. 120 drafts. Difference is steered minus unsteered. Lower style and perspective distances are closer to the October profile. Paired intervals use the existing bootstrap, seed 298.

No checkpoint-250 candidate met the frozen rule: October style mean at most −0.05 and interval high below 0, with the perspective, fixed-length, topic, citation, completion, and copying guardrails. Confirmation was not generated.

## Checkpoint 250, steered minus unsteered

| Candidate | October style | First 200 words | Perspective | Topic | Words | Questions | First person | Citation rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L15, α 0.5 | +0.063 [−0.068, +0.210] | +0.031 [−0.089, +0.204], n=8 | +0.038 [−0.189, +0.314] | −0.027 [−0.103, +0.051] | −52 [−332, +192] | −0.08 [−2.17, +1.67] | +2.2 [−3.0, +7.5] | +0.083 [0, +0.250] |
| L15, α 1.0 | +0.194 [+0.079, +0.307] | +0.054 [−0.050, +0.189], n=10 | −0.224 [−0.396, −0.048] | −0.015 [−0.138, +0.121] | +381 [+78, +683] | +6.50 [+2.58, +10.58] | +30.9 [+11.6, +54.2] | +0.500 [+0.250, +0.750] |
| L23, α 0.5 | −0.027 [−0.142, +0.081] | +0.047 [−0.014, +0.107], n=10 | −0.043 [−0.187, +0.084] | +0.057 [−0.051, +0.170] | +165 [−145, +459] | +1.17 [−0.92, +3.83] | +6.6 [−1.0, +17.6] | +0.167 [0, +0.417] |
| L23, α 1.0 | +0.052 [−0.063, +0.148] | +0.003 [−0.077, +0.078], n=9 | −0.168 [−0.370, +0.018] | −0.048 [−0.149, +0.065] | +402 [+101, +706] | +0.33 [−1.17, +1.67] | +10.9 [+4.2, +16.9] | +0.333 [+0.083, +0.583] |

Unsteered checkpoint 250 means, n=12: style 0.626, perspective 0.676, topic 0.795, 451 words, 2.9 questions, 5.8 first-person tokens, sentence-final rate 0.58, citation rate 0. Source 8-gram counts did not rise. The 8-gram repetition rate stayed 0. Paired fixed-400 style was not estimated: fewer than five topics had both drafts long enough. Sentence-final rate fell by 0.333 at L15 α 0.5.

Dear SaaStr and conventional slices are six topics each. None has an October-style interval entirely below zero. L15 α 1.0 is farther from the style profile in both slices, and both of those intervals exclude zero.

## Base model, steered minus unsteered

Unsteered base means: style 1.810, perspective 0.711, topic 0.843, 443 words.

L15 at both strengths moved October style and perspective farther away. L23 α 0.5 did not move style by a meaningful amount (+0.044 [−0.230, +0.274]).

L23 α 1.0 moved October style closer: −0.406 [−0.662, −0.148]. First-200 style, n=11, was −0.470 [−0.891, −0.062]. Fixed-400 style, n=6, was −0.397 [−0.672, −0.123]. Perspective moved the other way, +0.237 [−0.103, +0.633]. Topic coverage fell by 0.087 [−0.231, +0.058]. The steered mean style is 1.404. The unsteered checkpoint mean is 0.626, so this base-model movement does not reach the adapter.
