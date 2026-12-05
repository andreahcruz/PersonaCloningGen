# Next training experiment

Do not start it until this plan is accepted. Checkpoint 250 stays selected. This revision replaces the earlier 2,048 recommendation. That ceiling was a limit of the eager DPO loop, not of the card.

## What the measurements say

Checkpoint 250 trained sequences up to 13,494 tokens because its loss never stored the full vocabulary logits, and because it used cuDNN attention, 4-bit weights, and Unsloth checkpointing. The eager DPO loop stored those logits and a float32 log-softmax. At 5,137 tokens that allocated 20.6 GiB and spilled into shared memory.

Chunking the LM head at 1,024 tokens, and restricting attention to cuDNN, is the change that removes that spill. The full original article, 5,137 chosen tokens and 788 rejected tokens, now peaks at 9.2 GiB allocated and 13.2 GiB on the device, in 13.5 seconds, with a finite gradient. The largest single saving is the forced chunking. cuDNN attention removed about 1.5 GiB when the logits were still unsplit.

## Recommended ceiling

Use 5,137 tokens for the original 12 pairs. That is the longest chosen sequence in the set, and it is the smallest ceiling that keeps every one of those articles, including `blog:236`. The rejected strings are already under 896. Do not pad the other eleven articles to 8,192 or 16,384.

All 12 original pairs fit at this ceiling. An 8,192-token stress test on a different train document also fit, at 10.7 GiB allocated, 14.3 GiB on the device, and 21 seconds. That length is useful only if a later set is longer than 5,137. Dataset A and B peak at 5,355 and 5,230, which this audit did not rerun as pairs. They sit between the measured 5,137 pair and the measured 8,192 stress test. Sixteen thousand tokens were not demonstrated. The 13,471-token stress step finished, and its device counter stayed under 16,303 MiB, but PyTorch reserved 16.5 GiB and the step took 86 seconds. That is not a training ceiling.

## Controls

The chunked loss matches the eager sequence log probabilities within 1.2e-4 and the scalar loss within 1e-5. The existing 896-token adapters can stay the short-context control. They do not need to be retrained for this implementation change. The gradient elements are not inside a 1e-3 absolute tolerance. The largest gap was 0.039 on an element of 17.2. Report that if a future comparison treats the two implementations as the same optimizer trajectory.

Keep beta at 0.1, the learning rate at 5e-6, AdamW, one pair per step, and the completion mask. Cache reference log probabilities from checkpoint 250 with the adapter left on. Use the chunked sequential backward. Save steps 6, 12, 18, and 24. Score only the 24 development titles. Do not open the confirmation panel or the 32-topic test. Do not start this run as part of the memory audit.
