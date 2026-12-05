# Resource preflight

GPU: NVIDIA GeForce RTX 5070 Ti, 1487 MiB, 14509 MiB.
The training gate requires 8 GiB of dedicated free memory before the model load. Windows shared GPU memory is not counted.

Host RAM available: 11540398080 bytes.
The launch refuses to start below 6 GiB. Training stops if available RAM stays under 1 GiB for three optimizer-step readings.
Cache is released at an optimizer step when dedicated free memory is under 1 GiB, or when free memory is under 2 GiB and at least 1 GiB is reserved-but-unallocated, or when host RAM is under 4 GiB and at least 1 GiB is reserved-but-unallocated.

Disk free on this volume: 9387675648 bytes.
Checkpoints keep the two newest optimizer states. A host-RAM stop resumes from that state.

The one-step probe on blog:2628 finished before the 319-step schedule. The sequence was 13,494 tokens, the step took 21.7 seconds, and the loss was 2.532. Dedicated GPU memory stayed within the 16 GB card. The probe learning rate was 0 because its one-step horizon was shorter than the 10-step warmup; the real schedule uses those 10 warmup steps across 319 updates. The probe wrote `raw/long_probe` and did not write the training adapter.
