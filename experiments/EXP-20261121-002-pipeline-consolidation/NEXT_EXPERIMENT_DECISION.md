# Next experiment decision

Three candidates were compared against the executed mixture and the runs that already used it.

**A. Content-preserving style-transfer SFT.** This is the only objective in the set that has not already been trained. The pilot does not produce a trainable pair. Extractive edits do not change the author text. Local rewrites do not keep its meaning. Training A now would repeat the failed rewrite path.

**B. Mixture optimization with format-specific prompts.** The real mixture defect is specific: 700 X visits and 300 LinkedIn visits share one generic topic each. Replacing those two strings with no topic was already run in `EXP-20261113-002`. Task adherence fell, and checkpoint 250 stayed. Document-specific social topics were not human-approved in the later labeling passes. A prompt built by copying the opening of the post into the instruction would leak the target. B does not currently have a clean prompt to test.

**C. A staged blog-to-social schedule.** `EXP-20261114-003` already reordered these same 4,000 rows into format-pure windows, trained a fresh adapter, and missed the task-adherence gate. Another schedule on the same targets does not isolate a new intervention. Extra title-to-article epochs, including the 1,829-blog run that covered 1,604 of these documents, also failed to beat checkpoint 250.

## Recommendation

Do not launch a GPU training run from this audit.

The experiment worth preparing is A, and only after a person checks pairs whose neutral side keeps the numbers, names, qualifications, causal relations, and argument of an authentic train-owned target. Until that set exists, A, B, and C are not the next training job. B and C have already been measured closely enough that another run would not be a new test. Another title-only epoch, another seed, and a hyperparameter sweep are not the next experiment.
