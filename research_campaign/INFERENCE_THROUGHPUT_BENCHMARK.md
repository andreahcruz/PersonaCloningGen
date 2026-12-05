# Inference throughput

Multitask DPO pass 2, one process, no Unsloth import, `torch.inference_mode` around `generate`. The pinned environment was not changed. No FlashAttention switch and no compilation. The KV cache is the cache transformers builds inside `generate`.

## Profile

| Stage | Measurement |
|---|---|
| Model load, including the adapter | 7.963 seconds |
| Chat template plus tokenization, 4 prompts | 0.014 seconds |
| Time to the first generated token, 65-token prompt, greedy | 0.439 seconds |
| Sampled decode on the 12-title diagnostic set | mean 1,607 tokens in 99.0 seconds, 16.2 tokens/second, 0.61 articles/minute |
| Dedicated memory during those sampled drafts | about 9,400 MiB, shared 0 |
| Scoring 80 drafts with the October metrics | 1.3 seconds of CPU time |

The earlier 512-draft panel took 17.16 hours, about 0.50 articles/minute, and that job reloaded the 4-bit base for every adapter. Single-stream decode here is the same roughly 16 tokens/second. The long drafts, not the evaluator, are the cost.

## Batch sizes

The batch probe was greedy, at the 4,096 ceiling, on repeated short development prompts. Every row ran to 4,096 tokens. None stopped on EOS. Aggregate throughput rose, and per-batch latency rose because the batch waits for the full ceiling.

| Batch | Seconds | Aggregate tokens/second | PyTorch peak MiB | nvidia-smi MiB | Shared |
|---:|---:|---:|---:|---:|---:|
| 1 | 248.1 | 16.5 | 6,355 | 9,414 | 0 |
| 2 | 304.8 | 26.9 | 6,779 | 9,416 | 0 |
| 4 | 352.2 | 46.5 | 7,954 | 9,416 | 0 |
| 8 | 461.2 | 71.0 | 10,302 | 12,742 | 0 |

Batch 16 was not run. The implementation right-padded the prompts. Transformers warned that right padding is incorrect for this decoder-only model. A follow-up greedy check with left padding, 128 new tokens, and two prompts also failed to match the single-stream token ids. Batch outputs are therefore not valid generations. Bitwise reproducibility is not claimed. Batch size stays 1.

## What was not adopted

Unsloth fast inference is off because the locked loader does not import Unsloth. No attention backend, CUDA graph, or compile change was made. Caching of embeddings, retrieval, prompts, and scores is specified in the cache contract and was not built. The reproducible control remains one sampled sequence at temperature 0.7, top-p 0.9, repetition penalty 1.15, and 4,096 new tokens.
