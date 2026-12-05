# Experiment interpretation

The run tests one combined choice: supervise only authentic blogs, use every eligible blog once as a complete article, and add openings and continuations at about half and three-eighths of that count. It does not isolate "more blogs" from the removal of LinkedIn and X, the longer schedule, or the extra optimizer steps.

Checkpoint 250's executed blog visits were 1,600 complete, 800 opening, and 600 continuation, inside a mixture that also had social posts. This run used 2,721, 1,361, and 1,020, with no social visits. Supervised tokens were 3,843,024 against 2,986,457. Optimizer steps were 319 against 250. The cosine horizon and the 10-step warmup are therefore different.

The mean of the 319 logged step losses is 2.199. The last ten steps average 2.151. The trainer line `train_loss` 0.373 is only the last resume segment, steps 262 through 319, and is not the run loss. A lower loss is not evidence of a better persona.

On the eight development blogs, the new adapter is slightly closer to the corpus style profile than checkpoint 250, finishes sentences more often, and writes longer posts that still stop on their own. It also copies a few training spans and, in one draft, a tweet. The style gap is small, the sample is eight prompts, and the reference is not independent.

Checkpoint 250 stays the retained blog adapter. This adapter stays an experimental measurement. It is not promoted, and it is not a reason to run a second variant.
