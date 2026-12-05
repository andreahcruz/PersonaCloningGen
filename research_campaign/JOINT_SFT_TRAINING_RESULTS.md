# Joint SFT results

Two fresh LoRA runs used seed 29867, learning rate 1e-4, sequence limit 3,072, and four examples per step. The persona control saw only persona and topic rows. The joint run round-robined every kind. Neither run loaded pass 2. Checkpoints were saved at steps 20 and 40. Step 80 was not run.

| Run | Step seconds | Last loss | nvidia-smi peak | Torch reserved peak |
|---|---:|---:|---:|---:|
| Learning-rate probe, 1e-4, 12 steps | 130.4 | 1.2234 | 15,967 MiB | 19,554 MiB |
| Learning-rate probe, 2e-5, 12 steps | 43.2 | 2.0647 | 14,024 MiB | 12,980 MiB |
| Persona control, 40 steps | 113.6 | 2.6453 | 15,925 MiB | 16,978 MiB |
| Joint curriculum, 40 steps | 354.1 | 0.7166 | 15,970 MiB | 19,560 MiB |

The capacity steps add 11.6, 44.6, and 196.4 seconds. Sampled shared memory above the 16,303 MiB dedicated total was 0 throughout. Torch reserved more than the card on the longer joint and 1e-4 probe steps, so those steps are not treated as spill-free. The joint step that supervised 5,211 tokens took 36.4 seconds.

The persona loss stayed between about 2.6 and 3.2 because the targets are full posts. The joint loss fell when a step was a short template. Step 14 was 0.0433 on 52 supervised tokens. That is memorization of the capability rows, not a persona learning curve.

The executed loss was the mean of the four per-example token means. The plan's earlier sentence said a token-weighted mean. The optimizer was torch AdamW at a constant 1e-4, with clip 0.3. Historical fresh SFT used 8-bit AdamW, a cosine schedule, and a 16,384-token ceiling. Those were not repeated. Direct chat-template tokenization was used for the new adapters. Pass 2 was scored on the historical double-BOS path.
