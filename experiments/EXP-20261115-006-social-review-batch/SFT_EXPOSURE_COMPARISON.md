# SFT exposure comparison

No training file was written. Checkpoint 250 stays the selected adapter. The 220-post figure below is an expected keep from this 250-row batch, at the batch's own token rates. It is not a count of human approvals.

Supervised tokens count the author text plus the final end-of-turn token. A later one-epoch run with 16 examples per update is an exact number of updates only when the document count divides by 16. Remainders are reported and are not a reason to drop posts.

## The four exposures

| | A. Checkpoint 250 | B. Design A | C. Blogs plus about 220 reviewed social posts | D. Blogs plus the larger same-class pool |
| --- | ---: | ---: | ---: | ---: |
| Status | Trained and retained | Trained; did not replace A | Not reviewed and not launched | Eligible pool only; not labeled or reviewed |
| Documents in the file | 4,000 visits | 2,624 | 1,860 | 3,294 |
| Unique source documents | 2,630 | 2,624 | 1,860 | 3,294 |
| Unique families | 2,481 | one visit each; no repeated document | 1,860 documents; up to 14 social families also contain an ordinary blog | not re-counted |
| Supervised tokens | 2,986,457 | 2,190,077 | about 2,132,363 | 2,320,968 |
| Full optimizer updates | 250 | 164 | 116, with 4 documents left over | 205, with 14 documents left over |
| Warmup at that update count | 8 | 5 | 4 | 7 |

## Format shares

Checkpoint 250, by supervised tokens: complete articles 68.6% (1,600 visits, 2,047,689 tokens), continuations 20.2% (600 visits, 603,320), openings 7.6% (800 visits, 226,859), LinkedIn posts 2.6% (300 visits, 76,477), X posts 1.1% (700 visits, 32,112). Social posts are 1,000 of the 4,000 visits and 108,589 tokens, 3.6% of the file. Their instructions were the generic short-post lines.

Design A, by supervised tokens: blogs 95.0% (1,630 documents, 2,081,573), LinkedIn 3.5% (300 documents, 76,477), X 1.5% (694 documents, 32,027). No openings and no continuations. Social tokens are 108,504. The run did not beat checkpoint 250 on author-style fidelity.

Option C uses the 1,640 ordinary blogs already counted at 2,095,071 tokens. The social piece assumes a later review keeps 88% of each platform in this batch: 132 LinkedIn posts, about 31,420 tokens, and 88 X posts, about 5,871 tokens. Together that is about 37,292 social tokens and 1.7% of the combined file. Blogs would be 98.3% of the tokens. If every one of the 250 candidates were later accepted, social tokens would be the measured 42,377 and the file would be 1,890 documents, 2,137,448 tokens, with 2 documents left over after 118 full updates. Neither keep rate has happened.

Option D is the admitted-train pool in the same content classes as this review, using the class census from the prior readiness run: 423 LinkedIn arguments and anecdotes (103,723 tokens) and 1,231 X arguments, questions, and anecdotes (122,174 tokens). With the 1,640 blogs, the file is 3,294 documents and 2,320,968 tokens. Blogs are 90.3% of tokens, LinkedIn 4.5%, and X 5.3%. The census is `content-class-v1`. The later classifier restored two advice posts to the argument class, which does not change this scale. The 6,148 short X observations, 218,796 tokens, stay outside D. Adding them would make 9,442 documents and 2,539,764 tokens, with social text at 17.5% of tokens and 2 documents left over after 590 full updates. That extra slice is mostly very short posts.

## Style coverage and topic quality

Checkpoint 250 has the most optimizer updates and the only mix of openings and continuations. Its social supervision is a generic instruction on 1,000 short visits. Design A removed those auxiliary tasks, kept complete author text, and still had only 108,504 social tokens. More complete blog text did not replace the retained adapter.

A reviewed 220-post social subset would be the first file with topic-conditioned social instructions, and it would also be the smallest social exposure of the four. About 37,000 social tokens is roughly one-third of the social tokens already seen by checkpoint 250 and by Design A. Each post would be seen once. Design A already trained on 994 complete social documents and lost the style comparison. Two hundred twenty topic-checked posts do not add enough short-form exposure for a meaningful new style-focused candidate. The file would still be a blog run with a thin social supplement.

The larger pool in D is the first scale at which reviewed social text is more than a rounding error: about 226,000 social tokens and 1,654 posts, before any review losses. That is enough to be worth preparing, and it is still a blog-majority file. It is not ready to train. The posts do not have human-checked topics, and the short-observation mass is a separate decision because many of those posts are authentic and low value for author fidelity.

The practical order is to finish this 250-row review, then expand the same review to the non-short pool if the keep rate and the rejection reasons justify the hours. A human-verified 220-post subset is not a reason to launch the smaller training file.

Host RAM remains the binding constraint from Design A: free memory fell to 181 MiB while the GPU peaked at 11,281 MiB of 16,303. A later launch still needs at least 8 GiB free at the start, the GPU otherwise idle, context left at 16,384, and a stop if free RAM stays under 1 GiB.
