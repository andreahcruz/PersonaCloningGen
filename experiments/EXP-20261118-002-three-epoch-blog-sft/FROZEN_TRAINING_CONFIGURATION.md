# Frozen training configuration

| Item | Value |
| --- | --- |
| Base | `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec` |
| Initialization | Fresh rank-16 LoRA, alpha 32, dropout 0 |
| Targets | q, k, v, o, gate, up, down |
| Quantization | NF4, BF16 compute |
| Max sequence | 16,384 |
| Microbatch | 1 |
| Accumulation | 16 |
| Optimizer | AdamW 8-bit |
| Peak learning rate | 1e-4 |
| Schedule | Cosine over 644 steps, warmup 20 |
| Loss | Assistant-only token-mean cross-entropy |
| Packing | Off |
| Visits per epoch | 3,430 |
| Epoch seeds | 42, 43, 44 |
| Ordered visits | 10,290 |
| Optimizer steps | 644 |
| Save interval | 25 steps, two optimizer checkpoints kept |
| Screen steps | 100, 200, 215, 300, 400, 429, 500, 600, 644 |

The visit text is the preceding experiment's manifest. Validation and test documents are not in it. No fourth epoch is authorized.
