# Training trajectory

The seed-43 run and the original checkpoint-250 log both contain 250 optimizer steps. Mean logged loss differs by −0.0029. The largest absolute step gap is 0.010. Every band of 50 steps stays within 0.007 on the mean.

| Steps | Original mean loss | Seed 43 mean loss | Gap |
| --- | ---: | ---: | ---: |
| 1–50 | 2.335 | 2.334 | −0.001 |
| 51–100 | 2.165 | 2.164 | −0.001 |
| 101–150 | 2.145 | 2.143 | −0.002 |
| 151–200 | 2.138 | 2.134 | −0.004 |
| 201–250 | 2.106 | 2.100 | −0.007 |

Step 1 is 2.4964 originally and 2.4966 at seed 43. The first learning rate is 0 and the peak 1e-4 appears on the same later step in both logs. The final logged learning rate is 4.21e-9 in both.

The new process saw 2,986,457 supervised tokens across its resumed slices, the same count as the executed file. Host RAM stopped the process at steps 49, 116, 129, and 164. Each resume restored the adapter, optimizer, scheduler, and RNG and kept the 250-step horizon. The last slice's `train_loss` of 0.728 is that slice only and is not the run mean. The run mean of the 250 logged losses is 2.175.

This is still a near-replication. The original checkpoint was assembled by resuming segment-003 at step 100, and this run used Unsloth 2026.5.2 and Transformers 5.5.0. The loss path did not move with the seed under sequential, dropout-free updates.
