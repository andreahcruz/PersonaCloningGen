# Supervised adaptation results

Pass 2 was copied and not overwritten. Training was supervised cross-entropy from that copy, with a new AdamW state, at 2e-6, accumulation 4, and a 2,048-token ceiling. The authentic run was 200 steps. The preservation and synthetic runs were 40 steps each, reloaded from the same copy.

## What the runs say

The original failures were not fixed. Topic-conditioned X posts are still long, and supplied figures are still replaced by other numbers. The one echoed figure, $22.5 million written as $22.5M, is surrounded by an invented financing. The counterfactual $31 million does not appear.

The 200-step mixture, which added closed-vocabulary topic labels and optional format notes to historical tasks, moved mean blog style distance from 0.534 to 0.852. A 40-step preservation run did not. The topic-and-format addition is the run that failed preservation. It is not proof that every topic row is harmful, because the step counts also differ. It is enough to reject that checkpoint.

The synthetic branch was justified by the missing authentic fact pairs. Forty steps with the twelve templates repeated did not make the model state the supplied ARR, and the lost-generation blog moved from 0.514 to 0.839. The templates are not adopted.

Batch loss on the authentic run started at 2.65 and ended at 2.77. Those are different example batches, so the change is not a learning curve. Gradients stayed finite and were clipped at 1.0. The largest pre-clip norm was 13.3.

nvidia-smi memory sampled after each step stayed near 15,900 MiB of 16,303, and the script's shared-memory figure stayed 0. PyTorch's peak reserved counter during the long runs reached about 23,400 MiB. The single longest example, 2,003 tokens, updated at 13,181 MiB. The long-run reserved peak is a caveat, not a second successful capacity result.

## Answers

1. The application failures come from the generator. The historical X instruction has no real topic, and neither the user message nor the system message makes the model keep a supplied figure. Compact retrieval was already shown to fit. This campaign did not change that diagnosis.
2. The new supervision is 1,916 authentic rows: historical tasks that fit in 2,048 tokens, 356 closed-vocabulary topic rows, and 200 optional format notes. Twelve synthetic templates sit in a separate file.
3. Historical tasks and broad keyword topics were feasible. Independent social titles were not in the execution file. Authentic prompts whose required facts are also in the target, without mining the target, were not feasible. Missing-information refusals were not fabricated.
4. The screen was 16 matched steps at 5e-7, 2e-6, and 1e-5. Sequence ceilings of 1,024 and 2,048 each completed an update. Rank, alpha, targets, 4-bit NF4, and bfloat16 stayed at the pass-2 values.
5. 2e-6 was selected because 5e-7 barely moved the matched loss and 1e-5 moved it the most. The faster drop was not the selection rule. 1e-5 is also the older continuation rate that did not teach retrieval use.
6. The preservation-only probe held mean blog style. Adding topic labels and format notes for 200 steps did not. Adding synthetic templates for 40 steps did not teach figure use.
7. The model did not show context sensitivity. The $31 million counterfactual is missing in every arm.
8. Topic-conditioned X generation did not clear the gate. One founder draft is more on point. The other three are not a reliable medium.
9. Author-style distance regressed on the authentic and synthetic checkpoints. One founder draft is closer to a known position. That is not a perspective result.
10. Persona, dense retrieval, style examples, and LightRAG were not retested. The new adapters did not improve the generator enough to justify another stack.
11. A unified adapter is not preferable on this evidence, and neither is a split router. Pass 2 remains the one operational generator.
12. Still open: whether a much smaller rate, or a topic set with independent titles, could move X length without the blog regression. This campaign does not authorize that follow-up by itself.
13. The measured jobs took about 33 minutes of wall time on the 16 GB card. The authentic 200 steps were the long training piece, about 11 minutes together with the preservation probe.
14. Keep pass 2, temperature 0.7, top-p 0.9, repetition penalty 1.15, fine-tuning only on ordinary requests, and the 4,096-token total. Do not load the new checkpoints. Do not open the reserved evaluation sets.

## Deviations

DEC-038 said not to derive a training topic from the target. This run did, and only as a two-to-four-word vocabulary label, recorded as `closed_vocabulary_unique_keyword`. The resulting checkpoint was not promoted. The proposed 40 percent preservation mix and the 5e-7 SFT default were not used. The step budget was 200 and 40, not an open run. No DPO run was started.
