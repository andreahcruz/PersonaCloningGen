# Extended multitask DPO protocol

Written before pass 3 is evaluated. The two-pass budget was a design choice. Pass 3, steps 8,000 through 12,000, is authorized. Passes 4 and 5 are authorized only by `research_campaign/MULTITASK_DPO_CONTINUATION_CRITERIA.json`. The last legal step is 20,000. Checkpoint 250 stays selected.

## Recovered pass-2 versus pass-1 development contrasts

New minus previous. Lower style and perspective are closer to the author. Bootstrap seed 298.

| Metric | Difference |
| --- | --- |
| Full style | −0.028 [−0.080, +0.025] |
| First 200 words | +0.023 [−0.016, +0.062], n=24 |
| First 400 words | +0.024 [−0.021, +0.071], n=14 |
| Perspective | −0.081 [−0.225, +0.052] |
| Topic coverage | −0.020 [−0.081, +0.044] |
| Repetition | 0 |
| Citations | +0.042 [−0.208, +0.292] |
| Words | −75 [−288, +141] |
| Token cap | −0.042 [−0.208, +0.125] |

Pass 1 means: style 0.568, perspective 0.530, 847 words, cap 5/24. Pass 2 means: style 0.540, perspective 0.449, 771 words, cap 4/24. Pass 2 style versus checkpoint 250 excludes zero. Perspective versus checkpoint 250 includes zero. A near-zero loss is not evidence that the weights stopped moving.

## Recovered training dynamics

First-visit mean loss was 0.0026 for articles, 0.0027 for continuations, 0.0031 for openings, 0.0071 for LinkedIn, and 0.022 for X. Most first visits were already below 0.001 because earlier pairs had moved the policy. Second-visit mean gradients were about 4e-7 for articles and 0.027 for X. Update norms on the second visit stayed near 1e-4. Chosen sequence log probabilities fell in every task. Rejected sequence log probabilities fell by about 160 to 310 nats on the first visit. X per-token chosen change was larger than the X per-token rejected change, while the sequence sum still followed the long capped rejection.

## Preserved identities

Pass-2 adapter `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`, recomputed and matched. Dataset `57b3427ee926605fcfa65cd309657cc4c70ce6058abeb30502df059551101c6e`, recomputed and matched. The step-8,000 optimizer file is present, 335,922,723 bytes. No scheduler was used. The completed run did not save RNG state. Dropout is 0 and training does not sample, so the missing RNG state does not replace the optimizer. The continuation reads the old adapter, optimizer, pairs, and reference cache. It writes only under `experiments/EXP-20261129-001-dpo-multitask-extend/`.

## Resume configuration

Constant learning rate 5e-7, beta 0.1, sequence-summed DPO, batch one pair, ceiling 5,137, chunk 1,024, LoRA unchanged, reference checkpoint 250, reference cache reused. Pass orders use `random.Random(2984002)`, `2984003`, and `2984004` on the same 4,000 ids. Recovery checkpoints are every 1,000 steps. Only complete pass endpoints are generated and scored.

## Completed-run time

Recorded optimizer-step time sums to 22,738 seconds. Mean step time is 3.71 seconds for articles, 3.34 for continuations, 1.98 for openings, 2.09 for LinkedIn, and 1.74 for X. The reference cache took 2,625 seconds. Wall time was 31,363 seconds, leaving about 6,000 seconds for three full preference panels and startup. The per-step backward path is the main cost. Panel scoring and the reference cache are large but already bounded. A disposable pass-2 benchmark compared gradient checkpointing on and off. Loss matched. Relative gradient L2 was about 0.014 for X, opening, and LinkedIn examples, and about 1e-6 for one article. That short-task difference is larger than the historical 0.01 relative-L2 bar, which stays failed and is not treated as passed. Checkpointing stays on. The continuation reuses the reference cache and does not rescore a full preference panel except at the pass endpoint.

## Ending diagnostic

The automatic incomplete-ending rules were fixed before they were applied. On 20 held-out authentic sentence-final articles, none were flagged. On 20 deliberate mid-text cuts, all 20 were flagged. On 20 authentic endings without sentence-final punctuation, none were flagged. This is not a semantic-coherence judge and it is not a training gate. On the stored development drafts, high-confidence incomplete endings were 1, 2, 1, 1, 2, and 3 of 24 for checkpoint 250, original DPO, full-blog pass 1, full-blog pass 2, multitask pass 1, and multitask pass 2. Most other non-punctuation endings were left as abstentions. Natural end-of-turn is not substantive completion.
