# Inference context capacity

The active model is multitask DPO pass 2. Weights were not changed. The process loaded the pinned 4-bit base and the adapter with transformers and PEFT. Unsloth was not imported.

## Separate limits

| Limit | Value | What it is |
|---|---|---|
| Model `max_position_embeddings` | 131072 | advertised native capacity |
| Generation config `max_length` | 131072 | inherited default; `max_new_tokens` takes precedence |
| Tokenizer `model_max_length` | 131072 | no silent 2,008-token tokenizer cut |
| Blog body p90 | 2,007 tokens | EXP-20261108-011, 3,466 blogs |
| Historical output budget | 2,008 | corpus p90 ceiling in the production budget, one token above 2,007 |
| Pipeline window | 4,096 | `checkpoint250_pipeline.py` refuses prompt + budget above this window and does not truncate |
| Training window | 16,384 | longest admitted chat fits; longest blog chat is 13,494 |
| DPO pack ceiling | 5,137 | training-pack limit, not an inference window |

The 2,008 budget did not come from a 2,048 total-context leftover. EXP-20261117-001 records the blog ceiling as the corpus p90 body length. The 4,096 figure is a separate configured window that can hold a short prompt plus 2,008 new tokens. It is not required by the model. The later DPO evaluators kept 2,008 as the output budget and did not apply the 4,096 refusal.

## What was exercised

Each probe prefilled a real sequence of the stated length and then generated 32 tokens. That is a KV-cache stress, not a check that the API accepts the integer.

| Prefill | New tokens | Seconds | PyTorch peak allocated MiB | nvidia-smi used MiB | Shared MiB | Result |
|---|---:|---:|---:|---:|---:|---|
| 2,008 | 32 | 3.221 | 7,192.2 | 9,209 | 0 | completed |
| 4,096 | 32 | 4.463 | 11,209.0 | 13,071 | 0 | completed |
| 8,192 | 32 | 210.668 | 26,155.2 | 15,642 | 0 at the post-call snapshot | completed, not usable |
| 16,384 | — | — | — | — | — | CUDA out of memory; the failed request was a 32 GiB allocation |

The card has 16,303 MiB. The 8,192 prefill finished, but it was about 47 times slower than the 4,096 prefill and its PyTorch peak allocation exceeded the card. The post-call nvidia-smi reading was still under the dedicated total, so the shared-memory formula, which only compares the final nvidia reading with the card size, did not flag it. The runtime and the allocation peak are the evidence that 8,192 is not a reliable operating point. No 131,072-token generation was attempted.

## Frozen ceiling

The operational output ceiling is 4,096 new tokens. It is the largest tested total sequence that stayed fast, inside dedicated memory, and under a 14,500 MiB post-call line. A short canonical prompt plus 4,096 new tokens sits in the region the 4,096 prefill measured. An 8,192 total sequence was not reliable. Conditioned prompts must stay small enough that prompt tokens plus the output budget do not approach that 8,192 failure. The historical 2,008 evaluation budget is unchanged as a historical contract.
