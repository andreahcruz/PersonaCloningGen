# Pass-3 deterioration assessment

Date 2026-11-29. No production training and no independent panel were run. Checkpoint 250 remains selected. The multitask candidate slot remains pass 2, hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. Pass 3 remains preserved and is not the slot.

## Classification

No detected implementation difference in the DPO loss, gradient coefficients, checkpointing, attention backend, vocabulary chunk size, precision, quantization, batch size, clipping, tokenization, masks, or reference identity.

No detected restoration failure. The Adam step counters advance from 8,000 to 9,000 to 12,000, and the second-moment scale follows decay from the step-8,000 state. The learning rate, betas, epsilon, and weight decay match. Random-number state was absent and is not needed for this dropout-free update. Bit-level equality with a process that never exited was not tested, because that control does not exist.

No detected training-order defect. Pass 3 covers each of the 4,000 pairs once, does not replay pass 2, and does not pile any task at the start or end.

Evidence consistent with additional preference optimization under a saturated loss. By step 8,000 the pre-update loss is already near zero. Pass 3 keeps the margins large, pushes rejected sequences farther down in every task, and still moves the adapter by about 1e-5 to 2e-5 per step. AdamW weight decay is 0.01, so a near-zero gradient is not a stopped update. The same pattern already appeared inside the uninterrupted full-blog run: its second pass made perspective worse, with interval [+0.026, +0.203], without a resume.

Evidence consistent with task interference is limited. Every task's rejected sequence becomes less likely during pass 3, and article chosen sequence sums also drift down. Article per-token chosen probability barely changes, from −2.112 at step 8,000 to −2.115 at step 12,000. X gradients shrink from 0.027 in pass 2 to 7.6e-5 in pass 3. The logs do not show X steps taking over the pass. They also do not separate a shared preference push from interference among tasks.

Training-order sensitivity is not supported by the quartile counts. It is not ruled out as a path effect. The pass starts from an already saturated margin, and it still visits every pair, so order is an unlikely explanation of the endpoint gap.

Unresolved mechanism: which part of the continued update changes the development drafts. The style and perspective intervals exclude zero. The paired intervals for words, topic coverage, repetition, citations, and token cap include zero. The high-confidence incomplete count falls from 3 to 2. Gradient size is not treated as the cause of that generation change.

## Is pass 3 confounded?

No substantive resume or implementation defect was found. The pass-3 result should not be set aside as confounded. It remains evidence that another pass made both primary metrics worse than pass 2 on this reused development panel.

## Corrective experiment

A resume-repair rerun is not justified. A small reload-versus-uninterrupted diagnostic would not create the missing uninterrupted control for steps 8,001–12,000 unless that control were trained, and it would not explain the draft change. A task-ablation or weight-decay-only run would be a new experiment, not a correction of a detected defect. Neither is recommended, and neither was run.

The stopping decision stands. Passes 4 and 5 stay unauthorized. The independent selection panel stays unread.
