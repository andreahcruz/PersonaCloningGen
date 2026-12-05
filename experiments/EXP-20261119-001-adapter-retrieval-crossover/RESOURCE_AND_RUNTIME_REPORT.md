# Resource and runtime report

## Machine

NVIDIA GeForce RTX 5070 Ti, 15.92 GB reported by Unsloth at load. Torch 2.10.0+cu128, Unsloth 2026.5.2, Transformers 5.5.0. One GPU. Flash Attention 2 was unavailable and the run used Xformers. Host RAM at the audit was about 10 GB free, so arms were loaded one at a time and unloaded. No second GPU job was started.

## Time

| Stage | Generations | Process elapsed |
| --- | --- | --- |
| Screening, 4 arms × 12 × 2 | 96 | 36.0 min |
| Confirmation, 3 arms × 24 × 2 | 144 | 59.7 min |
| Style excerpts, 3 arms × 24 × 1 | 72 | 31.1 min |
| Total generated | 312 | about 2.1 hours of GPU process time |

Topic freeze, embedding, and scoring were a few minutes more. The wall clock stayed well under eight hours. The run stopped when the planned matrix was scored. Step 429 was not added.

Generation resumed by skipping completed `(arm, prompt_id, condition)` keys. No stage had to be restarted. No CUDA out-of-memory error. Individual drafts usually stopped on EOS in well under 2,008 tokens, often 300 to 800 tokens, which is why the throughput was closer to 15–60 seconds than to the older 3-minute budget.

## Disk

Raw generations are in `raw/generations.jsonl` and copied to `RAW_GENERATIONS.jsonl`. Frozen topics, evidence, and style excerpts are in the experiment root. Metrics are under `metrics/`. Original adapter files were only read. Their hashes matched the manifests named in the execution plan.

## Not consumed

The frozen 16+16 blog test file was not read as a generation set. No paid API was called. No training job was launched. LightRAG and PersonaRAG were not queried. The October evaluator source was not edited.
