# Training capacity

One fresh LoRA update was run at each sequence length. The example was the longest training row that fits, repeated for the four microbatches, with gradient checkpointing, NF4, and bfloat16. `nvidia-smi` memory was sampled every 250 ms during the forward and backward passes. Shared memory in the table is the amount by which that sample exceeded the 16,303 MiB dedicated total. Torch reserved memory is the allocator peak and can sit above the dedicated card without `nvidia-smi` showing a shared-memory remainder.

| Limit | Tokens in the example | Seconds for four microbatches | nvidia-smi peak | Shared above dedicated | Torch reserved |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 2,046 | 11.6 | 13,234 MiB | 0 | 11,332 MiB |
| 3,072 | 3,065 | 44.6 | 15,960 MiB | 0 | 18,068 MiB |
| 4,096 | 4,080 | 196.4 | 15,940 MiB | 0 | 18,980 MiB |

All three steps finished and the loss stayed finite. Only the 2,048 step kept the PyTorch reservation inside the dedicated card. The longer steps reserved about 18–19 GiB while the sampled `nvidia-smi` reading stayed just under 16 GiB. That is not evidence that the longer steps were free of shared-memory use. A 4,096-token microbatch also took about 49 seconds, so a run that often hits that length is both tight and slow.

The training limit is 3,072. A 4,096-token microbatch took about 49 seconds and the allocator reserved 18,980 MiB, so that length is not used for the campaign. The 3,072 step finished, and the in-step `nvidia-smi` sample stayed under the dedicated total, with the reservation still above the card. The run stops if a later step samples more than 500 MiB over that total.

Rows that do not fit are dropped. They are not cut and then called complete articles. At 3,072 the kept set is 5,785 rows and 4,015,457 supervised tokens: 1,511 of 1,573 articles, 576 of 593 continuations, and all 800 openings and 1,000 short posts. Persona supervised tokens fall from 2,808,344 at 4,096 to 2,540,727. Realization dollar rows fall from 1,387 to 1,326. The 2,048 limit would also have been safe, and it would have dropped the persona token count further, to 1,928,116. The counts are in `experiments/EXP-20261201-005-joint-curriculum/metrics/census.json`.
