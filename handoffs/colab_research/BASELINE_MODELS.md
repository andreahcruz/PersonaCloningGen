# Baseline models

## Checkpoint 250

| Field | Value |
|---|---|
| Directory | `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250` |
| Weights SHA-256 | `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` |
| Weights bytes | 83,946,192 |
| Base model | `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` |
| Base revision | `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec` |
| LoRA | r=16, alpha=32, dropout=0, no bias, no DoRA |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| PEFT | 0.19.1, `CAUSAL_LM` |
| Training file | `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl` |
| Train rows | 1,600 complete articles, 1,000 complete short posts, 800 openings, 600 continuations |
| Validation rows in that file | 16 |
| Selection | Lowest validation loss at step 250: 2.7042057514190674. Reloaded loss matched. |
| Report | `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/final_report.md` |

The adapter config's `base_model_name_or_path` is the workstation snapshot directory that corresponds to revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. Colab must not depend on that path. `shared/generation.py` rewrites it in a copy.

The historical loader `host_finetune.checkpoint250_pipeline.load_adapter` uses Unsloth and `local_files_only`. The Colab loader uses Transformers, PEFT, and bitsandbytes. A Colab load is not a bit-exact replay of the Unsloth kernel. GPU load of that path was not run while building this package (`UNVERIFIED`).

Decoding used with later comparisons: temperature 0.7, top-p 0.9, repetition penalty 1.15, from `host_finetune/compare_adapters.py`. The one-line blog prompt is in `host_finetune/checkpoint250_pipeline.py`.

Tokenizer files and `chat_template.jinja` sit in the checkpoint directory. Use them with the adapter.

`optimizer.pt` (86,893,987 bytes) is a training state. Inference does not need it.

## What checkpoint 250 is for

It is the performance benchmark: one-line prompt, retrieval off.

It is the right initial adapter only when the experiment asks whether a method improves that already adapted model.

A method that tests its own adaptation starts from the base revision above, with no LoRA, unless the paper names a different model.

## October relabel adapter

`EXP-20261003-005` records `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, LoRA r=16, alpha=32, two epochs, best eval loss 1.3316 at step 2674, seed 42. The manifest's adapter hash was pending. The path `host_finetune/output/lemkin_lora_relabel` was not in the workspace when this package was built. Treat that adapter as an optional historical comparison after the weights are recovered. It is not required for the ten methods.

## Model card

Training objective: supervised multitask loss on the 4,000-row mixture above, continued through step 250 from checkpoint 100. This is a token-mean multitask adapter. Square-root loss (`EXP-20261113-001`) and topic-free social instructions (`EXP-20261113-002`) did not replace it.

Strength shown on the spent 32-topic test: closer October style and perspective than the base model, with the paired intervals above. One checkpoint draft hit the 2,008-token cap.

Weaknesses: logical coherence and factual attribution were unresolved. Dense retrieval on this adapter moved style away in `EXP-20261114-004`. Several later SFT variants were not promoted. Judge calibration and repeated-prompt limits are in `EVALUATION_PROTOCOL.md`.

Validation limit: the training selector was 16 short or medium validation rows and loss, not a persona-score search over the 32-topic test.
