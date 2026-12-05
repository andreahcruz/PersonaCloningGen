# EXP-20261204-001 — architecture-search feasibility

Question: which 1B and 3B training and inference settings are actually fast on this workstation, and can a 32-step Llama 3.2 1B adapter stand in for a matched 3B adapter when ranking context components?

This run stops at that question. It does not start the 96-configuration search, DPO, or an install. PersonaRAG was not modified. The LightRAG snapshot directory was not modified. One hybrid query path wrote LightRAG's usual LLM response-cache entry inside the working store `artifacts/lightrag/model_f/storage_expand_v1`.

Held fixed: LoRA rank 8, alpha 16, dropout 0, targets `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`, AdamW 2e-5, weight decay 0.01, grad clip 0.3, assistant-token loss, seed 29804, sequence cap 2048, no CPU or disk offload. Attention implementation observed at train time was SDPA. FlashAttention 2 is broken in this environment, and the benchmark turns flash SDP off.

## Hardware

The expected workstation matches the machine that ran the study.

- GPU: NVIDIA GeForce RTX 5070 Ti, 16303 MiB, compute capability 12.0, BF16 supported. Driver 610.88, CUDA UMD 13.3, WDDM. Torch reports CUDA 12.8.
- CPU: AMD Ryzen 7 9800X3D, 8 cores, 16 threads. RAM 31.16 GiB.
- Training environment: `host_finetune/.venv`, Python 3.11.9. Torch 2.10.0+cu128, transformers 5.5.0, peft 0.19.1, trl 0.24.0, unsloth 2026.5.2, bitsandbytes 0.49.2, accelerate 1.13.0, datasets 4.3.0, xformers 0.0.35.
- bitsandbytes skipped its C++ extensions because torch 2.10 is below the 2.11 requirement. 4-bit training still ran and the losses stayed finite. That is not a claim that 4-bit dequantization is bitwise correct.
- `expandable_segments` is ignored on this Windows build. Unsloth reports a broken FlashAttention 2 install and falls back to xformers. The measured attention path is SDPA.

## Phase 1 — training

The ladder trains one full pass over the same 48 sequences (16 X, 16 LinkedIn, 16 blog). Throughput is supervised assistant tokens divided by optimizer-step time. The context workload adds a donor excerpt. The bare workload does not. A mixed batch pads to the longest row. A bucketed batch stays inside one medium.

Fastest stable context configuration, the workload that matches mixed-context prompts:

| Model | Precision | Batch | Bucket | Checkpoint | Supervised tok/s | Real tok/s | Allocated MiB | GPU util |
|---|---|---:|---|---|---:|---:|---:|---:|
| 1B | BF16 | 2 | medium | on | 1887 | 3528 | 6641 | 80% |
| 1B | 4-bit | 2 | medium | on | 1828 | 3417 | 5298 | 83% |
| 3B | BF16 | 2 | medium | on | 942 | 1762 | 9659 | 93% |
| 3B | 4-bit | 2 | medium | on | 911 | 1703 | 5722 | 92% |

BF16 is the faster stable choice at both sizes, by about 3 percent. 4-bit uses less memory and does not raise throughput.

Batch 4 on the context workload is slower at both sizes (1B BF16 609 tok/s, 3B BF16 417 tok/s) even though it fits. On shorter bare sequences the peak moves to batch 4: 1B BF16 3568 supervised tok/s, 3B BF16 1661. Those bare rates are a different workload and are not the rate for blog-length training.

Medium bucketing is the useful batching change. The same 1B BF16 batch of 2 falls from 1887 supervised tok/s bucketed to 1166 when X, LinkedIn, and blog share a padded batch. Sequence packing was not implemented. Gradient accumulation of 2 at physical batch 1 is slower than physical batch 2 (1B 1574 vs 1887; 3B 878 vs 942).

Gradient checkpointing stays on. 1B BF16 with it off sat at about 15743 MiB and 100 percent GPU and did not finish the epoch within five minutes. 1B 4-bit with it off timed out at 300 seconds. 3B with it off ran the short buckets and then raised CUDA out of memory. The partial token rate on that OOM row is only the steps that finished.

On this context workload, 1B at 1887 supervised tok/s is 2.00 times the 3B rate of 942. A model load is 4.5–6.5 seconds for 1B and about 6–10 seconds for 3B. Adapter initialization is 1.2–1.9 seconds. A rank-8 1B checkpoint save in the ladder was 0.35 seconds. The optimizer step itself is about 2 milliseconds on 1B and 3 milliseconds on 3B. Forward and backward dominate.

## Concurrency and adapter reuse

Two processes training the fastest 1B configuration (BF16, batch 2) were stopped after 235 seconds. The GPU stayed near 15775 MiB and 100 percent utilization. One worker finishes that epoch in about 11 seconds of optimizer time plus about 8 seconds of loading.

Two batch-1 workers did finish. Aggregate throughput was 900 supervised tok/s. Each worker fell to about 810–840 tok/s, against 1662 for one batch-1 worker and 1887 for the optimized batch-2 worker. Wall time was 46 seconds for two epochs, which is slower than running those two epochs one after another. Four workers were not launched. Concurrent independent training is rejected for the search.

A shared-base multi-LoRA trainer was not integrated. The practical reuse path is in-process. After two update steps, `reset_lora_parameters` on 112 LoRA modules took 0.01 seconds, the frozen `q_proj` norm did not change, a new AdamW state was empty, and the reset weights differed from the trained weights. Calling Unsloth `get_peft_model` after `delete_adapter` raises `KeyError: 'default'`. The reset draws a new initialization, so a later run that needs a recorded init has to set the seed before the reset. Reloading the 1B base costs about 4.7 seconds plus 1.3 seconds of adapter setup, so reuse saves about 6 seconds per additional adapter.

## Inference

Generated tokens per second below are aggregate, greedy, 48 new tokens, after a short warmup. Prompt lengths are the actual bench prompts: about 53, 200–330, and 770–840 tokens.

| Model | Precision | Short, best batch | Medium, best batch | Long, best batch |
|---|---|---|---|---|
| 1B | BF16 | 586 at batch 16 | 485 at batch 16 | 328 at batch 16 |
| 1B | 4-bit | 474 at batch 16 | 445 at batch 16 | 312 at batch 16 |
| 3B | BF16 | 286 at batch 16 | 201 at batch 16 | 115 at batch 8 |
| 3B | 4-bit | 274 at batch 16 | 194 at batch 16 | 128 at batch 16 |

BF16 is again a bit faster except on the long 3B prompts, where 4-bit batch 16 edges BF16 batch 8. Prefill at these lengths is a small fraction of a 48-token generation (for example 0.42 seconds of prefill versus 2.34 seconds to generate a 1B batch of 16 long prompts).

Single-request context probe, 32 new tokens:

| Prompt tokens | 1B BF16 tok/s | 3B BF16 tok/s | 3B 4-bit tok/s |
|---:|---:|---:|---:|
| 512 | 54 | 35 | 32 |
| 1024 | 58 | 33 | 30 |
| 2048 | 48 | 9.4 | 25 |
| 3072 | 36 | 2.8 | 19 |
| 4096 | 27 | not run after the drop | 2.7 |

3B BF16 generation stays healthy through about 1024 prompt tokens and then collapses. 3B 4-bit holds up through 3072 and collapses at 4096. 1B slows gradually through 4096. The proxy evaluation prompts, after LightRAG was filled, max out at 690 tokens, which is inside the healthy 3B BF16 band. Training at cap 2048 with checkpointing and batch 2 is a different, stable workload.

The panel itself, 144 generations per model including the base and the adapter, took 331 seconds on 1B and 551 seconds on 3B. That realized ratio is 1.67, smaller than the long-prompt bench ratio, because many X and LinkedIn generations stop early.

## Phase 2 — data and training

Shared set from the admitted corpus, validation prompts only for evaluation, train rows only for updates and retrieval. PersonaRAG is absent. Seed 29804.

- Train pool: 48 blog, 48 LinkedIn, 48 X, recipes C0–C7 round-robin. One blog C7 row (`blog:823`, 2210 tokens) was dropped. 142 rows remained.
- Eval: 9 validation prompts (familiar, fact, opinion) × 8 recipes = 72 prompts. The final test split and the 30-topic gold file were not scored.
- Dense retrieval used `lemkin_train_only` (21193 documents) and CPU `nomic-embed-text`. Two X rows had no supporting dense hit (`x:16787` C6, `x:10328` C4) and were trained without a factual section.
- LightRAG hybrid, evidence budget 2, 45 queries, about 6 minutes, all 18 eval C5/C7 prompts received evidence.
- Persona profile sha256 `a9e9831e58218496bd1d195e1f360a0245c6a99fb4f5f15bb6e6a68086b3f513`.

A medium-sorted 32-step run would have updated only on X and the start of LinkedIn. The trainer round-robins medium batches. The 32 steps saw 22 X, 22 LinkedIn, and 20 blog examples. Both models used BF16, batch 2, accumulation 1, checkpointing on.

| Model | Loss step 1 → 32 | Supervised tokens | Step seconds | Wall seconds | Trainable tensors changed |
|---|---|---:|---:|---:|---|
| 1B | 4.26 → 2.84 | 25923 | 16.1 | 16.8 | 224 / 224 |
| 3B | 4.18 → 2.79 | 25923 | 30.0 | 30.8 | 392 / 392 |

The loss drop mixes short and longer examples, so it is a weak adaptation measure. Every trainable tensor moved. Checkpoints are `raw/adapters/{1b,3b}/step_0000`, `step_0016`, and `step_0032`. Final adapter sha256: 1B `0a2c9e1c40e3ea5aa4de4cffe49e2fc6a0305aa9641002b2daa7367bbb87ccda`, 3B `f4aa82939fae040d473d9794ea4aebd8243547ae4dd0e4c76fb5a4d887872c77`.

## Phase 2 — scores

288 generations: 2 sizes × base and step 32 × 8 recipes × 3 mediums × 3 prompts. Greedy. New-token caps were 80 for X, 256 for LinkedIn, and 480 for blog. 180 of 288 hit the cap. The existing completion gate treats a ceiling stop as unfinished, so blog joint success is mostly zero for both models and is not a ranking signal. Topic overlap at a threshold of two content words is saturated (almost every cell is 3/3), so its Spearman correlation is undefined.

Joint success here means finished, inside the platform character limit, on the requested topic, and not an 8-word copy of the system prompt. Parts are stored separately in `metrics/proxy_metric_table.json`. No new composite was added. No LLM judge was run. With three prompts per cell, the correlations are preliminary.

Spearman of the eight recipes, 1B versus 3B:

| State | Medium | Joint | Style distance | Perspective distance | Evidence-word overlap |
|---|---|---:|---:|---:|---:|
| Base | blog | 0.29 | 0.07 | -0.62 | 0.98 |
| Base | LinkedIn | 0.66 | -0.33 | -0.38 | 0.98 |
| Base | X | -0.34 | 0.19 | 0.76 | 0.96 |
| SFT | blog | -0.22 | 0.05 | 0.38 | 0.97 |
| SFT | LinkedIn | 0.52 | -0.07 | 0.62 | 0.95 |
| SFT | X | 0.64 | 0.12 | -0.10 | 0.85 |

What agrees:

- Evidence-word overlap rises for both models when Dense RAG or LightRAG is in the prompt. C0 is about 0. Combined dense context is the high end (SFT blog C6: 1B 23 words, 3B 34 words). This is lexical uptake, not a factual audit.
- On X after the short SFT, both models are best at C0 or C3 (format only) and worse once retrieval is added. 1B joint counts out of 3: C0 3, C3 3, C4 2, C5 0, C6 1, C7 0. 3B: C0 2, C3 2, C4 1, C5 1, C6 0, C7 1.
- On LinkedIn after SFT, C0 or style-only C2 beat profile-only, format-only, and the combined recipes for both models.

What does not agree:

- Style distance ranks. After SFT, 1B blog style is closest at C3 (1.70) and C2 (1.79), and C0 is among the farthest (2.02). 3B blog style is closest at C0 (1.72), and C3 moves away (1.85). Using 1B to drop the context-free blog baseline, or to keep a format-heavy recipe, would reverse the 3B style order.
- Perspective ranks swing from negative to positive across mediums and training states.
- LightRAG versus dense on LinkedIn joint: 1B SFT C5 is 0/3 and C6 is 1/3; 3B SFT C5 is 1/3 and C6 is 0/3.
- Copying an 8-word span happened in 13 of 288 generations, more often in 3B dense and LightRAG cells (spans 8–14). 1B under-represents that failure.
- 1B base X exceeds 280 characters on several context recipes (C1, C4, and C7 are 0/3 inside the limit). 3B base keeps more of those posts inside the limit.

The short SFT does not make either model a Lemkin writer. Fact-prompt blogs still open like generic startup posts ("As a startup founder") and run into the token cap. Style distance stays high on blogs (about 1.7–2.0).

## Counterfactual

The planted fact was a company's ARR, swapped between $4 million and $40 million, with no retrieval.

- Blog and LinkedIn, both sizes: the number in the output changes with the prompt, and the other number does not appear. The surrounding sentences are almost the same template. Author voice is not preserved. LinkedIn drafts announce themselves ("Here's a LinkedIn post").
- X, 1B: both prompts return "I can't help you with this request." The fact is absent. That refusal did not appear in the 288-cell panel.
- X, 3B: both prompts attempt a post. The $4 million case is written as "$4M" in the title, and the $40 million case says "$40 million". Both hit the 80-token cap, so they are unfinished. The automatic substring "4 million" misses the "$4M" spelling.

Both sizes can carry a planted number in a long prompt. 1B fails the same check on X by refusing. That is a context-use failure, separate from retrieval quality.

## Cost of a later search

Rates used: the measured 32-step wall (1B 16.8 seconds, 3B 30.8 seconds, including load) and the measured SFT panel (1B 193 seconds, 3B 318 seconds, for 72 generations). Prompts are assumed to stay under about 700 tokens, as this panel did. A 3B BF16 prompt near 2048 tokens would multiply generation time by roughly three. Retrieval for a prompt set of this size is about 6 minutes once, then cached. DPO was not measured.

| Plan | 1B | 3B |
|---|---:|---:|
| 4 mixed-context adapters, 32 steps, 72-gen eval each | 14 min | 23 min |
| 8 adapters on the same budget | 28 min | 47 min |
| 96 adapters, 32 steps, 72-gen eval each | 5.6 h | 9.3 h |
| Progressive 96, then 24 more 32-step updates, then 8 updates of 64 steps, with a 72-gen eval after each stage | 7.5 h | 12.5 h |

Training is the small part. Ninety-six 1B adapters are about 27 minutes. Ninety-six 1B evaluations are about 5.2 hours. The same split for 3B is about 49 minutes of training and 8.5 hours of evaluation. The progressive row assumes those extra step counts. Reusing the loaded base saves about 6 seconds per adapter on 1B, which is real and small next to evaluation.

DPO assumption, not a measurement: one DPO step costs three SFT steps, 3 finalists, 100 steps, then the same 72-gen eval. That is about 17 minutes on 1B and 30 minutes on 3B. Measure DPO before relying on it.

Concurrency is not in the table. It was slower than one optimized worker.

## Recommendation

Use 1B for an initial screen and 3B for selective confirmation.

1B is the right first filter for failures that showed the same direction at both sizes: X running past 280 characters, a generation that does not finish, a refusal, and a prompt that gets no lexical uptake from its evidence. It is the wrong filter for style rank, perspective rank, and a choice between Dense RAG and LightRAG. Those need a 3B confirmation before a configuration is dropped. Anything that would be installed still needs the production 8B path. This study did not benchmark 8B.

The reason for the hybrid, rather than an all-3B search, is cost shape. Training is cheap at both sizes, and 1B evaluation is about 1.7 times faster on the prompt mix we actually scored. The reason against an all-1B search is the style reversal on blog and the unstable perspective correlations. n=3 and the blog token cap mean even the agreeing X result is a pilot, not a decision.

## Reproduction

```text
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-001-arch-proxy-feasibility/config/bench_train.py
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-001-arch-proxy-feasibility/config/bench_infer.py 1b bf16
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-001-arch-proxy-feasibility/config/prepare_proxy_sft.py --lightrag
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-001-arch-proxy-feasibility/config/train_proxy.py 1b bf16 2 1 1 32
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-001-arch-proxy-feasibility/config/train_proxy.py 3b bf16 2 1 1 32
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-001-arch-proxy-feasibility/config/generate_proxy.py 1b bf16
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-001-arch-proxy-feasibility/config/generate_proxy.py 3b bf16
host_finetune/.venv/Scripts/python.exe -B experiments/EXP-20261204-001-arch-proxy-feasibility/config/score_proxy.py
```

The training ladder is resumable from `metrics/train_bench.jsonl`. Generation is resumable from `raw/generations.jsonl`.
