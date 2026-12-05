# Reproducibility limitations

This is one extra seed. Two seeds do not estimate the distribution of training outcomes.

The original checkpoint was kept after several failed continuation segments and later model comparisons. Comparing a new seed with an already selected checkpoint can favor the selected one. This study does not correct that selection.

The reproduction is near, not exact. The original optimizer state at step 100 was restored from an earlier process. This run started at step 0 in the current environment. `full_determinism` was false in the original arguments. Diagnostic validation loss was not computed. It did not choose the original weights, because the kept checkpoint is the last step.

LinkedIn and X development prompts are the original generic instructions. Sixteen seeds on one instruction are not sixteen topics, and the bootstrap intervals for those formats are too narrow if read as topic-level evidence. X style required a scoring correction: the source file uses `text`. The generations were not changed for that correction.

The October 30-topic panel was not reused. The reserved blog test sample was not generated. Automated style distance is not a complete measure of voice. Coherence and writing quality were not given a separate numeric judge beyond the blind excerpts.
