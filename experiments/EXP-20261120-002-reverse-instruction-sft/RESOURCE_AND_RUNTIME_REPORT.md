# Resources

Preflight at the start of training, before Arm A:

- Host RAM free: 16.97 GiB of 31.16 GiB. The start gate is 6 GiB. It passed.
- GPU: NVIDIA RTX 5070 Ti, 14,111 MiB free of 16,303 MiB, utilization 1%. The start gate is 8 GiB free. It passed.
- Disk free on the project volume: 24.96 GiB.
- No second training process was running. Steam, Firefox, Edge, and Cursor were open. They were not closed.

Arm A started from checkpoint 250 with 1,829 examples and 115 steps. The first steps took about 26 to 38 seconds. Flash Attention 2 was unavailable, so the run used Xformers, the same fallback as EXP-20261119-002.

Arm A ran for 4,814 seconds and finished. Arm B’s three segments ran about 1,326, 1,550, and 745 seconds. The stops were the host-RAM floor, not a GPU out-of-memory error. Free RAM was about 13 GiB at each resume and fell under 1 GiB during the long segments. Development generation then wrote 72 drafts and exited 0. Scoring was CPU work. No second GPU job overlapped training. No paid API was called.
