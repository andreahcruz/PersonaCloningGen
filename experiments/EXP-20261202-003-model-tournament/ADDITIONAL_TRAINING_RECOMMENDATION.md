# Additional training recommendation

No further weight training is justified before an independent evaluation of the routed ordinary-writing configuration. This file does not authorize training.

The tournament already has a checkpoint for the two ordinary-writing jobs that failed the older four-prompt screens. Pass 2 writes the finished blogs and the continuations. DPO step 735 writes X posts inside 280 characters and finishes more LinkedIn posts than pass 2. Epoch 2 step 1816 ties pass 2 on blogs and does not hold X length. Interleaved step 3632's screen blog advantage did not survive 10 fresh blogs. Temperature 0.5 and repetition penalty 1.25 made pass 2's in-limit founder X post longer, so decoding does not replace the social checkpoint. Guidance, dense retrieval, LightRAG, PersonaRAG rewrite-and-rerank, and the combinations that were run did not beat fine-tuning only on fresh requests.

## Options

### A. No further training

This is the recommendation for ordinary writing. The remaining ordinary gaps are unstable topic adherence on the social checkpoint and scattered unfinished drafts. They are real, and they are not large enough, at one draft per cell, to spend another training run before the reserved evaluation. Existing checkpoints already cover blog completion and X length.

### B. More social topic labeling

Not recommended. DPO step 735's X misses are not confined to the thin cells. A second seed missed frequent sales leadership and hit thin product-market fit. The length failures of the other checkpoints happen on posts that already contain the requested words. The 7,038 unanchored X posts are context-free persona supervision. Relabeling them with the same anchors would mostly repeat the same rejections. The 47 AI-capped posts stay persona rows.

### C. Medium-specific DPO

Not recommended now. A later social preference run could be justified only if an independent evaluation still shows subject misses at about the confirmation rate: 5 of 10 X topic hits and 8 of 10 LinkedIn topic hits for DPO step 735, with a seed reversal on leadership. Inference did not fix that. Guidance, retrieval, and the two decoding changes left topic unstable, and one full-stack X draft reversed the author's usual hiring timing.

If that evaluation reproduces the miss rate, the change would be a new preference set on the DPO step 735 adapter, with rejected drafts that leave the requested subject and chosen drafts that stay on it and inside the medium limit. The expected benefit is a higher subject-hit rate without giving up the 280-character contract. The cost is on the order of the 735-pair run, plus the cost of building pairs. The risk is the one this DPO already showed: social length can improve while blog completion and topic adherence do not. Acceptance would be a fresh development panel of at least 10 X posts and 10 LinkedIn posts, pre-registered, with topic hits above step 735 by a margin set before generation, finished-in-limit rate no lower than step 735, and pass 2 left untouched. That experiment is not authorized.

### D. A modified multitask loss-weighting experiment

Not recommended. The measured gaps are medium routing and topic adherence, not a loss-scale problem. The second epoch already changed the optimization regime and did not beat pass 2 on the broader blog panel. Another weighting pass would not tell us which existing checkpoint to freeze.

### E. Retrieval-conditioned supervision

Not recommended as the next run. LightRAG and dense excerpts fit inside the 4,096-token budget and did not improve finished style, completion, or perspective over the adapter alone. A future curriculum that pairs a train-owned graph note with the author's continuation, and keeps the note out of the loss, is still a coherent experiment if the goal changes to teaching the model to use a graph note. It is not the remedy for the ordinary-writing ranking, and it was not built.

### F. An earlier second-epoch checkpoint

Not recommended. Epoch 2 step 1816 was the competitive point on the earlier blog trajectory and was confirmed. It ties pass 2 on 9 of 10 blogs and fails the 10-post X panel by length. The other second-epoch checkpoints were farther on that earlier blog screen and were not regenerated. An earlier checkpoint is not a reason to expect a better social writer.

### G. Another substantive SFT epoch

Not recommended. One second epoch, fresh AdamW, peak 5e-6, was already run from the interleaved checkpoint. On this panel it is not a better blog writer than pass 2 and it is not an X writer. A new epoch would need a deficiency that no existing checkpoint covers. Ordinary blogs and X length are already covered by two different checkpoints.

## Grounded writing is a separate gap

Every persona adapter scored 0 of 7 on the matched fact probe. The base model scored 5 of 7 and still applied a forbidden churn rate and invented dollar amounts. Putting the figures in the user turn did not make the persona adapters use them. Retrieval would not supply the fictional companies in that probe. A figure-fidelity preference set is the kind of training that could address this, and it is not a medium-style DPO and not another SFT epoch. It is not recommended as the next ordinary-writing experiment. Grounded persona writing stays unsupported. The base model remains the stronger figures writer, with the distractor failure disclosed.
