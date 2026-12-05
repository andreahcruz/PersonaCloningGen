# Inference capacity and memory benchmark

Measured in `experiments/EXP-20261201-001-medium-aware-architecture` on the RTX 5070 Ti (16,303 MiB). The active adapter is multitask DPO pass 2, directory hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. The base is `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`, loaded with transformers 4-bit NF4, double quantization, and bfloat16 compute. Unsloth was not imported. Adapter weights were not changed.

The raw record is `experiments/EXP-20261201-001-medium-aware-architecture/metrics/capacity.json`. The field `process_end_memory` was captured after the ladder, so its peaks are process lifetime, not the memory immediately after load.

## Separate limits

| Limit | Value |
|---|---|
| Native `max_position_embeddings` | 131,072 |
| Inherited `generation_config.max_length` | 131,072. `max_new_tokens` takes precedence when both are set. |
| Largest fast prefill that also decoded | 4,096 tokens, then 64 sampled tokens |
| Largest prefill that completed but is not usable | 6,144 tokens |
| 8,192-token prefill | Not run. The ladder stopped after 6,144 failed the usable rule. |
| Forced output that completed inside the guard | None. The 4,096-token EOS-suppressed stress stopped at 3,328 new tokens. |
| Adopted reliable total sequence | 4,096 tokens |
| Blog, X, and LinkedIn output ceilings | Still the empirical ceilings in `MEDIUM_GENERATION_CONTRACTS.json`. A call uses `min(ceiling, 4096 - prompt tokens)`. |

Hardware capacity is not the useful context amount. A 4,096-token prefill is fast. A 6,144-token prefill is not an operating point.

## Effective parameters

The checkpoint generation config is not the operational call. It stores temperature 0.6, top-p 0.9, `top_k` null, `min_p` null, `typical_p` null, repetition penalty null, `min_new_tokens` null, `use_cache` null, `output_logits` null, and `cache_implementation` null. EOS ids are 128001, 128008, and 128009. Its pad id is 128004.

Quality calls override that config: temperature 0.7, top-p 0.9, repetition penalty 1.15, sampling on, pad id 128009, and the same three EOS ids. `top_k`, `min_p`, `typical_p`, and `min_new_tokens` stay unset. Batch size is 1. The installed transformers generate path sets `logits_to_keep=1` when the model accepts it. This model does.

## Attention, logits, and cache

The loaded attention implementation is SDPA. On a 512-token probe, the default path and the math kernel both took 0.181 seconds. The cuDNN kernel ran in 0.680 seconds. FlashAttention is not available in this torch build. The memory-efficient and flash SDPA kernels aborted because the grouped-query head counts do not match. The quality path stays on the default kernel. No backend change was adopted.

A 2,048-token forward with full logits returned shape `[1, 2048, 128256]` and used 10,448 MiB. The same forward with `logits_to_keep=1` returned `[1, 1, 128256]` and used 10,292 MiB. Peak allocated memory was 7,239.8 MiB either way. The last-position path is supported and slightly smaller in the nvidia-smi reading. It is already what `generate` uses. This comparison does not show a numerical equivalence of the two logit tensors, and it was not used to change decoding.

The KV cache device on the ladder forwards was `cuda:0`. The dynamic cache remains the default. A static cache was not adopted, because it would reserve the maximum length before the request needs it. Allocator retries and out-of-memory events were zero on the recorded ladder steps.

## Special-token path

The historical closeout call renders the chat template as text and then tokenizes that string. That path produced 51 tokens on the probe and two BOS ids (128000). Calling `apply_chat_template(..., tokenize=True)` produced 50 tokens and one BOS id. Greedy decoding for 32 tokens diverged: both heads start `31765, 328, 5418, 2645, 25`, and the sixth token differs. The two paths are not equivalent. Quality generation keeps the closeout double-tokenization path so it stays comparable to the reused panel drafts.

## Input ladder

Each length was a real forward prefill with `logits_to_keep=1`, followed by 64 sampled tokens at temperature 0.7, top-p 0.9, and repetition penalty 1.15. The stop reason on every completed decode was length, because the probe asked for 64 tokens.

| Input | Prefill seconds | Decode tokens/second | nvidia-smi used MiB | Peak allocated MiB | Reserved MiB | Shared MiB | Usable |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2,048 | 0.909 | 15.381 | 10,359 | 7,239.8 | — | 0 | yes |
| 4,096 | 2.611 | 14.798 | 14,292 | 11,208.9 | — | 0 | yes |
| 6,144 | 84.641 | 1.732 | 15,390 | 17,514.0 | 18,100 | 0 | no |

The 6,144 step did not raise a CUDA out-of-memory exception, and nvidia-smi shared memory stayed 0. PyTorch still peak-allocated 17,514 MiB and reserved 18,100 MiB, both above the 16,303 MiB card, and decoding fell to 1.7 tokens per second. Prefill also exceeded the 60-second usable rule. That combination is rejected. The 8,192 input was not attempted.

## Output stress

A short blog prompt was then decoded in 256-token greedy chunks with EOS suppressed, so the run would not stop early. This is a hardware diagnostic, not a quality draft. The 4,096 ceiling stopped at 3,328 new tokens after 235.8 seconds because nvidia-smi used memory reached 15,866 MiB. The guard is 15,500 MiB. Shared memory was 0. At that snapshot the allocator reserved 16,774 MiB while only 5,606.7 MiB was allocated, so the process was fragmented. The stress also followed the 6,144 prefill, so this is not a clean measurement of a fresh 4,096-token completion. The 6,144 and 8,192 output ceilings were not started.

Earlier closeout and integration runs did finish natural blog generations under a 4,096 new-token cap, including sequences up to 6,039 tokens at 12,713 MiB in the integration pilot. Those remain historical evidence. This process did not reproduce a clean forced 4,096-token completion.

## Operating region

The reliable total sequence is 4,096 tokens. Prompt budgets inside that region are 768 tokens for blog requests and 1,536 tokens for X and LinkedIn. The effective new-token cap is the smaller of the medium ceiling and `4096 - prompt tokens`. A 768-token blog prompt therefore still allows 3,328 new tokens, which covers the train conventional p95 of 3,140 tokens. A long blog completion and a long supplement are not stacked into the 6,144-token regime.

Natural EOS stays on. There is no minimum generation length. The campaign aborts a quality call if shared memory appears or nvidia-smi used memory reaches 15,800 MiB.

The later quality run stayed inside this region. The longest blog completion in the ablation was 3,298 new tokens from a 294-token prompt, 3,592 tokens in total. The longest conditioned prompt was a LinkedIn full stack at about 1,000 tokens, with at most 768 new tokens. No quality call hit the memory abort. `expandable_segments` was requested and the installed PyTorch reported that it is not supported on this platform, so the allocator was unchanged.
