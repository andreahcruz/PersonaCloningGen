# Existing metric results

Functions, unchanged: `style_distance` and `reference_profile`, `fixed_length_distance` at 200 and 400 words, `topic_coverage` and `repetition` from the October scorer, `sentence_final`, and `local_coherence` from `experiments/EXP-20261120-001-style-first-panel/config/panel.py`. That local-coherence function is the mean Jaccard overlap of content words in adjacent sentences. It is not an argument score.

Profiles are the same validation-reference construction as the October scorer: 162 Dear SaaStr posts and 483 conventional posts, with the frozen validation prompt ids excluded. The test file was not read. Differences are checkpoint 250 minus base, paired by title, using `summarize_paired` with seed 298. A negative style or perspective difference means checkpoint 250 is closer to the reference. No measures were averaged into one quality score.

Fixed-length rows drop a draft under that word count, so those contrasts have fewer than 24 pairs.

| Span | Metric | Pairs | Mean difference | 95% interval |
|---|---|---:|---:|---|
| Full draft | Style | 24 | −1.211 | −1.384 to −1.042 |
| Full draft | Fixed 200-word style | 21 | −0.901 | −1.130 to −0.677 |
| Full draft | Fixed 400-word style | 14 | −0.684 | −0.795 to −0.554 |
| Full draft | Perspective | 24 | −0.169 | −0.333 to −0.022 |
| Full draft | Topic coverage | 24 | +0.019 | −0.059 to +0.093 |
| Full draft | Repetition | 24 | −0.001 | −0.002 to +0.000 |
| Full draft | Local coherence | 24 | +0.006 | +0.002 to +0.010 |
| First 200 words | Style | 21 | −0.901 | −1.130 to −0.677 |
| First 200 words | Perspective | 21 | −0.125 | −0.356 to +0.111 |
| First 200 words | Local coherence | 21 | +0.003 | −0.002 to +0.007 |
| First 500 tokens | Style | 24 | −1.163 | −1.327 to −0.994 |
| First 500 tokens | Perspective | 24 | −0.175 | −0.371 to +0.008 |
| First 500 tokens | Local coherence | 24 | +0.006 | +0.003 to +0.009 |

Style is closer for checkpoint 250 on the full draft, the first 200 words, and the first 500 tokens. The intervals exclude zero. Perspective is closer on the full draft; the first-200-word and first-500-token intervals include zero. Topic coverage and repetition do not separate the arms. Local coherence is slightly higher for checkpoint 250 on the full draft and the first 500 tokens. That is a small lexical-overlap difference. It does not say the arguments are more consistent, and it does not say fine-tuning damaged coherence.
