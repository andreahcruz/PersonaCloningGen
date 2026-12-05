# Seed sensitivity

Outcome on the predeclared pooled comparison: the two seeds are similar. Pooled style and perspective intervals both include no difference, and both means are well under 0.05. Blog intervals do the same. This does not show that the recipe is optimal. It shows that this second seed did not move the pooled author-distance scores outside the usual uncertainty.

The training loss is closer than the generations. The largest step-loss gap is 0.010. Dropout is 0 and the visit order is identical, so the seed changes the LoRA draw and residual CUDA randomness, not the example sequence. A small initialization change can leave the loss curve almost unchanged and still change length and short-form wording.

Two format-specific gaps are larger than their paired intervals, with the dependence caveat above:

- On the shared X instruction, seed 43 is farther from the author on style and perspective.
- On the shared LinkedIn instruction, seed 43 writes about 94 more words. Its style and perspective intervals still include no difference, and the point estimates are closer to the author rather than farther.

Checkpoint 250 does not look unusually favorable on blogs or on the pooled scores. It does look closer on the shared X prompt. That is one prompt family, not evidence that the original seed won a broad search.

The run is a near-replication, not an exact reproduction. Current Unsloth and Transformers builds, a fresh process, and omitted diagnostic validation loss are real differences. They did not produce a different loss trajectory. The generation gaps should not be assigned to the seed alone, and they also should not be assigned to a large optimization failure, because the logged losses match.
