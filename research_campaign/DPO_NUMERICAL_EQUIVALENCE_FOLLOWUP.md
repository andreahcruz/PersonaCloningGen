# Gradient follow-up

The absolute element test from the memory audit stays a failure. The largest gap there was 0.039 on an eager element of 17.2. That line was 1e-3, and this follow-up does not change the result.

## Criteria fixed before the run

`experiments/EXP-20261126-007-dpo-full-document/config/ACCEPTANCE_CRITERIA.json` was written before `grad_followup.py` ran. Training was allowed by that file only if every line below held. The 1e-3 absolute test was not one of those lines.

| Check | Predeclared line |
| --- | ---: |
| Float64 cosine of the concatenated LoRA gradients | at least 0.999 |
| Relative L2, `‖chunked − eager‖ / ‖eager‖` | at most 0.01 |
| Max `|diff| / |eager|` among elements with `|eager| ≥ 1` | at most 0.01 |
| One AdamW step, max absolute weight difference | at most 1e-5 |
| Sequence log-probability absolute gap | at most 0.005 |
| Float32 hidden-gradient relative L2, chunked cross-entropy versus one full-vocabulary cross-entropy | at most 1e-4 |
| 2,048-token chunk-boundary relative L2 | at most 0.01 |

The script exits 3 when any line fails. It did. `training_allowed` in `metrics/grad_followup.json` is false. The criteria file was not edited afterward.

## What was compared

Both sides started from checkpoint 250, on the same preference sequences, with the adapter on. The eager side was one joint backward. The optimized side was the sequential backward used in training: margin weights detached, chosen and rejected run separately, 1,024-token loss chunks. Prompt tokens were masked. The three cases were a complete short pair at a zero margin, the same pair truncated at 896 so the chosen end-of-turn token is not supervised, and that short pair again after one eager AdamW step so the margin is nonzero. A separate 2,048-token chosen sequence checked a chunk boundary. Existing adapter directory hashes were checked first and matched the recorded identity files, including checkpoint 250, the original 12-pair adapter, both replay seeds at steps 6, 12, 18, and 24, both dataset-sensitivity adapters, and the content-matched adapters.

## Measured gradients

| Case | Cosine | Relative L2 | Max absolute | Relative error where `|g| ≥ 1` | Eager norm | Chunked norm | One-step weight gap | Chosen log-prob gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short, complete, margin 0 | 0.99994575 | 0.01049 | 0.0189 | inside the other lines | 108.73 | 108.86 | 1.00e-5 | 6.1e-5 |
| Truncated 896, margin 0, end-of-turn not supervised | 0.99995715 | 0.00940 | 0.0867 | 0.0234 | 163.13 | 163.39 | 1.00e-5 | 1.2e-4 |
| Short, complete, nonzero margin | 0.99994225 | 0.01112 | 0.00183 | no element reached `|g| ≥ 1` | 9.35 | 9.33 | not a second acceptance step | — |
| 2,048-token chunk boundary | 0.99995622 | 0.00946 | 0.0660 | 0.0219 | 193.76 | 194.02 | — | — |

The recorded misses are the short-complete relative L2 (0.01049), the truncated relative element error (0.0234), and the nonzero-margin relative L2 (0.01112). The script also lists "nonzero relative element." That fourth flag is a gate artifact: `relative_max` is null because every eager element is smaller than 1, and the gate treats a missing ratio as a failure. It is not evidence of a large relative element error. The 0.01112 relative L2 on that case is a real miss.

Per-layer relative L2 on the short complete pair runs from about 0.54 percent at layer 31 to 1.74 percent at layer 0. Every layer from 0 through 31 moves. The largest absolute element on the truncated pair, 0.0867, is in layer 1, and the neighboring layers are the same order of magnitude. There is no single broken layer.

## Higher-precision check

The implementation check was a float32 cross-entropy on detached hidden states. One call used the full vocabulary. The other summed the same tokens in 1,024-token chunks. The loss difference was 0. The hidden-gradient relative L2 was 0. The maximum element difference was 0. Chunk summation, the causal shift, and the `-100` prompt mask reproduce the full-vocabulary gradient exactly in float32.

That leaves the bf16 fused backward. Unsloth computes the gradient with `grad_and_value` during the forward and multiplies the saved gradient by the scalar loss weight. The eager path builds a float32 log-softmax. A relative L2 near 1 percent, a cosine of 0.99994 to 0.99996, and an exact float32 chunk check are the pattern of bf16 rounding and accumulation order. They are not the pattern of a shifted label, a dropped end-of-turn token, a doubled loss scale, or a chunk that was omitted. The zero-margin loss remains `log(2)`. The one-step AdamW weights differ by at most 1.0e-5, which is the predeclared weight line and is about two learning-rate steps at 5e-6.

## Decision

The discrepancy is not a substantive gradient implementation error, so the loss code was not rewritten before training. The predeclared 0.01 relative lines were still missed, and those misses stay in the record. The matched 896-token arm is the control that keeps the implementation change visible against the eager replay. Checkpoint 250 was not modified. Its safetensors hash was the same before and after both training arms.
