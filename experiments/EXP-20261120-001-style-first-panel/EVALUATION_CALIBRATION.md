# Evaluation calibration

The October 2026 evaluator was not edited. Style distance is still the mean absolute z-score from `host_finetune.voice_distance` on the 40 unchanged train blog references. Perspective distance uses only the four frozen perspective features and the same z-score function. No new number averages these components.

Data are validation blogs whose source families are absent from train, from the frozen 32-prompt validation sample, and from the untouched test file. Existing checkpoint-250 drafts are the 32 validation generations already stored in `EXP-20261118-001`. The test file was not read as text.

Direction in the tables is the degraded or model text minus the authentic article. For a distance, a positive mean means the authentic article is closer to the reference. For topic overlap and local coherence, a negative mean means the authentic article scores higher.

## What separates authentic writing

| Contrast | n | October style | First 200 words | Character 4-gram | Rhetorical L1 | Topic Jaccard | Local coherence |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| Sentence shuffle | 24 | +0.001 [−0.001, +0.004] | −0.025 [−0.070, +0.020] | +0.003 [−0.001, +0.007] | +0.035 [−0.011, +0.088] | 0 | **−0.018 [−0.026, −0.009]** |
| Generic corporate paragraph | 24 | **+0.414 [+0.366, +0.460]** | **+0.343 [+0.269, +0.411]** | **+0.233 [+0.206, +0.259]** | **+0.566 [+0.474, +0.657]** | +0.101 [+0.087, +0.117] | **−0.036 [−0.045, −0.028]** |
| Repeated "Related posts" plus a short opening | 24 | **+0.855 [+0.777, +0.951]** | **+0.208 [+0.151, +0.270]** | **+0.218 [+0.189, +0.245]** | **+0.380 [+0.226, +0.542]** | +0.064 [+0.043, +0.085] | +0.008 [−0.009, +0.027] |
| First 80 words only | 24 | **+0.498 [+0.409, +0.611]** | **+0.427 [+0.354, +0.508]** | **+0.225 [+0.196, +0.253]** | **+0.511 [+0.350, +0.684]** | +0.084 [+0.054, +0.116] | +0.012 [−0.010, +0.036] |
| Another author's-family article under this title | 24 | 0.000 [−0.060, +0.063] | 0.000 [−0.092, +0.094] | 0.000 [−0.039, +0.039] | 0.000 [−0.128, +0.127] | **−0.036 [−0.046, −0.026]** | 0.000 [−0.013, +0.013] |
| Saved checkpoint-250 draft | 32 | **−0.088 [−0.150, −0.023]** | −0.031 [−0.100, +0.033] | **−0.074 [−0.107, −0.046]** | +0.041 [−0.063, +0.144] | **−0.023 [−0.032, −0.016]** | **−0.015 [−0.022, −0.009]** |

Bold intervals exclude zero. Perspective distance agrees with October style on the generic paragraph (+1.411 [+1.206, +1.636]) and on the boilerplate (+0.283 [+0.126, +0.448]). On the saved drafts it includes zero (−0.094 [−0.217, +0.032]). Eight-word repeat rate did not move on the controlled degradations. It is not a useful separator here.

The generic paragraph contains the title, so its higher topic Jaccard is not evidence that generic prose is more on topic. The topic-swap row is the topic test.

## Does this disagree with October style?

Yes, on three comparisons.

1. Sentence order. October style, the first-200-word style distance, the character n-gram, and the rhetorical bigram distance all include zero after the sentences are shuffled. Adjacent-sentence content overlap falls, and that interval excludes zero. October style cannot see that damage.

2. Topic. Swapping in another validation article does not move October style. Title-word overlap falls, and that interval excludes zero.

3. The saved drafts. Full-draft October style ranks checkpoint 250 closer to the train centroid than the authentic article, and the interval excludes zero. The first 200 words do not: that interval includes zero. Topic overlap and local coherence rank the authentic article higher, and those intervals exclude zero. The character n-gram agrees with full-draft October style, not with the first-200-word result.

The character n-gram agreed with October style on all 24 authentic-versus-generic pairs where October was outside the 0.05 tie band. On the shuffled pairs October never left that band, so there was no preference to agree with.

A distance to the train mean is not an authorship decision. A draft can sit nearer the mean than a real article does. That is why a lower October score on a generation is not, by itself, evidence that the generation is more authentic than the author.

## Exemplar selector

The selector saw only the title. It kept train essays whose content-word overlap with the title was under 0.08, then picked the essay nearest the train style centroid. On 24 held-out articles the style-cosine advantage over a random off-topic essay was +0.085 [−0.047, +0.211]. The interval includes zero. The same essay, `blog:525`, was selected for every development title (`distinct_development_exemplars: 1`). Identical excerpts were already measured in `EXP-20261119-001` and did not improve style. Condition E was not generated.
