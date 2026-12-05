# Question

Can the joint curriculum be trained at a longer sequence, and can topic-conditioned social supervision be built from the posts the joint model actually saw?

# Held fixed

Pass 2, the EXP-20261201-006 checkpoints, the reserved evaluation sets, and the EXP-20261201-007 metrics. The punctuation rule in that run was not edited. Inference remains on the validated 4,096-token total budget. 6,144 was not repeated: a 4,096 training backward already allocates more than the 16,303 MiB card, so a larger prefill has no memory hypothesis that would fit.

# What this run measured

Completion-assessment.v1 marks all five pass-2 and all five step-120 DEC-043 blogs finished. The old punctuation rule marked one on each side. On 732 authentic blogs of at least 80 words that already end in a period, a parenthesis note, or a closed quote, the false-negative rate is 2.7 percent. On 800 deliberate cuts, the false-positive rate is 0.4 percent.

The review labels and the joint rows share the `medium:line` id scheme. Of 55 accepted X labels, 54 are admitted train posts that were never in the 700-row execution sample. New labels were built from the 682 joint X posts and 290 joint LinkedIn posts. A label is kept only when a taxonomy anchor appears in the post and that category is the nearest anchored prototype. The kept file has 115 X rows and 193 LinkedIn rows across 16 topics. AI adoption is 152 of 308 rows because those posts contain an AI anchor. That share has to be capped in any schedule. 573 posts had no anchor and were left unlabeled.

One unsaved LoRA update, two microbatches, gradient checkpointing:

| Length | Allocated MiB | Reserved MiB | Dedicated used MiB | Seconds | Fits dedicated |
| --- | --- | --- | --- | --- | --- |
| 2048 | 10328 | 12206 | 13889 | 6.8 | yes |
| 3072 | 13016 | 16248 | 15933 | 77.1 | yes, 55 MiB of reserve left |
| 4096 | 17478 | 23134 | 15916 | 81.2 | no |

`nvidia-smi` memory.used stays near the 16,303 MiB card while PyTorch reserved 23,134 MiB at 4,096. The driver reports shared memory as N/A. BAR1 stays at 16,355 MiB at every length, so it is not the spill. The spill is the gap between the dedicated counter and the PyTorch reservation. `expandable_segments` was not run: allocated memory itself is already over the card at 4,096, so a smaller cache would not make the update fit.

`nvidia-smi` memory.used stays near the 16,303 MiB card while PyTorch reserved 23,134 MiB at 4,096. The driver reports shared memory as N/A. BAR1 stays at 16,355 MiB at every length, so it is not the spill. The spill is the gap between the dedicated counter and the PyTorch reservation. `expandable_segments` was not run: allocated memory itself is already over the card at 4,096, so a smaller cache would not make the update fit.

The full blog and LinkedIn pass kept 510 of 1,402 posts under that compatibility rule. A later 8-word overlap filter dropped 111 of those as near-copies. LightRAG was not built as training supervision. It was used only as one 90-word graph note at inference.

A first training attempt stopped at step 11 because the caching allocator reserved 18,620 MiB while sequences stayed within 2,048. No checkpoint was saved. Releasing the cache after each step kept the next 40-step run inside the card. That checkpoint lost the founder-led sales blog to the token ceiling and wrote a 2,650-character X post, so it was not the start of the long run.

The coverage pass started from step 120, visited 14,525 unique packed rows once, and used 3,490,389 supervised tokens in 3,632 steps. Step time was 8,005 seconds. Reserved memory peaked at 14,478 MiB. Loss means by fifth were 2.236, 2.175, 2.346, 2.713, and 2.678. The rise coincides with the schedule reaching short posts. Checkpoints are `raw/coverage/step_0363`, `step_0908`, `step_1816`, `step_2724`, and `step_3632`.

On two blogs, style means were 0.620 at step 120, 0.634 at 25 percent, 0.773 at 50 percent, 0.726 at 100 percent, and 0.577 after DPO. DPO used 579 controlled pairs, beta 0.1, and learning rate 5e-7. It restored blog style and kept both blogs finished. It made the LinkedIn draft short and farther from the author. The pre-DPO final checkpoint remains the better X and LinkedIn writer on this screen.

The architecture screen on the DPO weights left every component in the prompt. The full stack used 362 to 442 prompt tokens and still had more than 3,600 output tokens. It did not improve the drafts. Nothing was promoted. Pass 2 stays the operational writer.
