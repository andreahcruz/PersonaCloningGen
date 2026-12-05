# Completion analysis

The completion gate passes a non-empty answer that ends at a sentence boundary. Early EOS does not fail a sentence-final answer. A token-cap stop fails when the cut is mid-sentence. The production ceilings are 768 tokens for blog and talk, 320 for LinkedIn, and 160 for X.

The +0.142 pooled gain is 17 net cells out of 120. Gains minus losses by medium:

| Medium | Checkpoint 250 final | Expanded final | Cells gained | Cells lost | Net |
|---|---:|---:|---:|---:|---:|
| Blog | 0.233 | 0.233 | 5 | 5 | 0 |
| LinkedIn | 0.100 | 0.400 | 10 | 1 | +9 |
| X | 0.133 | 0.200 | 5 | 3 | +2 |
| Talk | 0.067 | 0.267 | 6 | 0 | +6 |

Nine of the 17 net cells are LinkedIn. Six are talk. Blog does not contribute.

LinkedIn stop behavior explains the gain. Checkpoint 250 hit the length ceiling on 26 of 30 posts and only 1 of those 26 was sentence-final. The expanded adapter stopped on EOS for 19 of 30, and 11 of those 19 were sentence-final. One length-capped expanded post was also sentence-final. The gain is earlier EOS that lands on a sentence, not a higher rate of finished length-capped posts.

Blog and talk still mostly hit the 768-token ceiling. Blog length stops were 20 of 30 for checkpoint 250 and 18 of 30 for the expanded adapter. Sentence-final rates stayed 7 of 30. Authentic blog posts in the expanded training file have a median of 725 words, above what a 768-token ceiling can hold, so both models are cut off by the production limit.

Authentic LinkedIn posts in that file have a median of 149 words and a 90th percentile of 440. X posts have a median of 52 words. Expanded LinkedIn answers averaged 191 words, checkpoint 250 averaged 236, and both sit above the authentic median. The completion gain is not "the model learned to write the authentic short post." It is "the model stops before the 320-token ceiling more often." The posts under 80 words are 4 of 30 LinkedIn cells and carry a style delta of +0.352. Half of those four are sentence-final. Short and finished is not the same thing as closer to the author.

X is mostly still length-capped (21 and 22 of 30). Its completion change is two net cells. Its style delta is slightly negative.

The established gate already separates sentence-final text from early EOS. This comparison shows the pooled completion number is a LinkedIn and talk EOS shift sitting on top of unchanged blog behavior.
