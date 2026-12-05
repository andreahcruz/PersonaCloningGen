# Style regression

The frozen October 2026 comparison is unchanged. Positive style distance means farther from the author profile. The expanded adapter's pooled distance versus checkpoint 250 is +0.034, interval [+0.008, +0.060], on 90 blog, LinkedIn, and X rows. Talk has no style profile.

| Medium | Full-text mean delta | n |
|---|---:|---:|
| Blog | +0.031, interval includes zero | 30 |
| LinkedIn | +0.100, interval [+0.053, +0.152] | 30 |
| X | −0.028, interval includes zero | 30 |

The same `style_distance` function, applied only as a diagnostic and not as a new selector, was run on slices when both drafts had at least 200 words.

| Slice | Blog mean delta (n=28) | LinkedIn mean delta (n=15) |
|---|---:|---:|
| First 100 words | −0.009 | +0.008 |
| Middle 100 words | −0.019 | +0.019 |
| Last 100 words | +0.031 | +0.026 |

The official fixed-length score, first 100 words of blog and LinkedIn drafts long enough to score, was +0.005, interval [−0.032, +0.042]. Openings of the long drafts are not where the pooled regression sits.

Length of the expanded adapter's own output is associated with the full-text delta. These bins are descriptive.

| Medium | Expanded-adapter length | n | Mean style delta |
|---|---|---:|---:|
| LinkedIn | 0–79 words | 4 | +0.352 |
| LinkedIn | 80–179 words | 8 | +0.126 |
| LinkedIn | 180–399 words | 18 | +0.032 |
| Blog | 400 or more words | 22 | −0.019 |
| Blog | 180–399 words | 7 | +0.174 |
| X | 80–179 words | 25 | −0.038 |

LinkedIn means were 191 words for the expanded adapter and 236 for checkpoint 250. Blog means were 488 and 529. X means were 108 and 102. The project's length note already says this distance moves closer as drafts get longer, so the LinkedIn gap is partly a length association. That does not by itself prove the short drafts are worse writing.

Surface features from the same style function, as mean change from checkpoint 250 to the expanded adapter: LinkedIn numbers per 100 words −1.31, contractions +0.49, SaaS terms +0.40, tradeoff cues −0.12. Blog numbers per 100 words −1.13 and SaaS terms −0.34. These are associations with the score, not a cause.

Sentence-final drafts are not the style problem by themselves. The short LinkedIn EOS posts are. See `LINKEDIN_BEHAVIOR.md` and `COMPLETION_ANALYSIS.md`.
