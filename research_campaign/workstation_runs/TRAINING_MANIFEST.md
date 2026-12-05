# Training manifest

| Item | Value |
|---|---|
| Experiment | `EXP-20261122-008-styleadapted-identifier` |
| Base | Cached `meta-llama/Llama-3.1-8B`, NF4, double quant, bfloat16 compute |
| Instruct target | Pinned snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec` |
| Documents | 1,637 train blogs |
| Steps | 103, one pass, batch 1, accumulation 16 |
| Adapter | rank 16, alpha 32, dropout 0, seven Llama projections |
| Seed | 42 |
| Learning rate | 1e-4, cosine, warmup ratio 0.03, grad norm 0.3, AdamW 8-bit |
| Final SHA-256 | `6a26e68aad5382a73c6d94332f7a0441f0a08d2802e8d5846177c5252d195fcc` |
| Smoke SHA-256 | `db30e5ade42ee5ba8c16fc4810caeaae9dd1849d9988fb31a72b5a91654f1a15` |
| No-prefix control | `0c441f6933b65a7397e0877c31513872ba389cb0854cd70eaf4803a8c9ec846f` |
| Checkpoint 250 | `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, unchanged |
| Logged-step loss mean | 2.159 across 103 steps |
| Resumed-process loss | 0.946, steps 58–103 only |

The first process saved `adapter/checkpoint-57` and stopped. The second process resumed that checkpoint and wrote `adapter/final`. `transfer/` is a copy of those tensors with `base_model_name_or_path` set to the pinned instruct snapshot.
