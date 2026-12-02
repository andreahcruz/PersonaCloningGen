# Musk DPO round 2: full data and mixed negatives (val prompts, 2026-12-01)

**Runs.** Both trained with `musk_dpo/scripts/train_dpo.py` at commit 860e781 (clean), Colab T4, plain Llama 3.1
8B Instruct 4-bit, beta 0.1, lr 1e-5, LoRA r16/a32, batch 1 x 8.

| Adapter | Data | Epochs | Steps | Time | Final loss |
|---|---|---|---|---|---|
| dpo (pilot) | 101 paraphrase pairs | 3 | 39 | 4.6 min (L4) | 0.10 |
| dpo_full | 530 paraphrase pairs | 2 | 134 | 2.15 h (T4) | 0.13 |
| dpo_mixed | 530 paraphrase + 594 base-model pairs | 1 | 141 | 2.26 h (T4) | 0.14 |

Reward accuracy was 1.0 well before the end of both runs (margins about 4.8): they fit the training pairs fully.

## Evaluator fix found by this run (v1 -> v2)

The notebook scorecard said dpo_mixed 0.78 vs real tweets 0.79. Reading the outputs showed why: 94-97% of the new
models' posts open with a curly quote and use curly apostrophes. Elon's iPhone tweets use curly typography and the
classifier's negatives mostly do not, so v1 had learned "curly = Musk". v2 makes curly and straight forms identical
and removes a lone wrapping quote, in training and at scoring (`evaluator/textclean.py`; v1 kept in `model_v1/`,
`textclean_v1.py`). v2 validation: AUC 0.933 (v1 0.938); real tweet beats its neutral rewrite 71% (v1 76%); real
beats base-model post 81% (v1 85%). All numbers below are v2. Notebook 08 bundle rebuilt (sha b0d3cbc9).

## Scores (142 val prompts, v2)

| | Base | Pilot | Full | **Mixed** | Elon's real tweets |
|---|---|---|---|---|---|
| Sounds like Elon (style view) | 0.339 | 0.486 | 0.554 | **0.630** | 0.763 |
| Sounds like Elon (all words) | 0.589 | 0.691 | 0.781 | 0.793 | 0.886 |
| Content similarity to real tweet | 0.730 | 0.706 | 0.672 | 0.655 | 1.000 |
| Says the same thing (NLI) | 0.448 | 0.425 | 0.396 | 0.430 | 0.978 |
| Contradicts the real tweet | 9.9% | 4.9% | 12.0% | 8.5% | 0% |
| Passed the gates | 139 | 141 | 142 | 142 | 142 |
| Share of the gap to Elon closed (style) | - | 35% | 51% | **69%** | - |

Paired (same prompts, bootstrap 95% CI):
- mixed minus base: style **+0.291 (+0.228 to +0.352)**, content -0.076 (-0.098 to -0.054), NLI -0.018 (n.s.)
- mixed minus pilot: style +0.144 (+0.080 to +0.206), content -0.052 (-0.073 to -0.031)
- mixed minus full: style +0.075 (+0.018 to +0.132), content -0.018 (-0.036 to 0.000)
- full minus pilot: style +0.068 (+0.009 to +0.127)

## Habits vs Elon (independent of the classifier)

| Share of posts with | Base | Pilot | Full | Mixed | Elon |
|---|---|---|---|---|---|
| hashtag | 26% | 41% | 51% | 29% | 2% |
| "!" | 39% | 46% | 70% | 54% | 16% |
| ALL CAPS word | 6% | 11% | 42% | 40% | 2% |
| curly typography | 0% | 1% | 97% | 99% | 14% |
| median words | 19 | 15 | 15 | 11 | 18 |

Mixed negatives fixed most of the hashtag drift (51% -> 29%), but both new models write hype ("BIG NEWS!",
"CRUSHED", "WOW!") that Elon does not. His real voice on these prompts is dry and understated ("looks good",
"parameters nominal"). Some mixed outputs also invent details (a "halloween hailstorm"; "next week" instead of
"in about a week").

## Verdict

dpo_mixed is the best model so far by a clear, significant margin and closes about 69% of the style gap on unseen
prompts, without copying any training tweet. It is not "as good as Elon": the classifier does not punish hype, and
content drifts more than with the pilot. Do not touch test / chrono_test yet.

## Next (round 3, on val)

1. On-policy negatives: generate with dpo_mixed on train briefs and use its hype outputs as extra rejected answers
   (iterative DPO), so the model learns "not hype" the same way it learned "not plain".
2. Less drift: beta 0.3 or about half the steps (reward accuracy hit 1.0 early in every run).
3. Report the habits table next to the classifier score every time (now in `evaluator/rescore_v2.py`).
