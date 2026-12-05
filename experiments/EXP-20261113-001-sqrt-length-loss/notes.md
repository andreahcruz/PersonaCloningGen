# Square-root length loss

Question: does weighting each full-document visit by the square root of its supervised length preserve long-form author style while changing format-specific behavior, relative to the token-mean adapter at checkpoint 250?

The 250-step run finished. The result is in `final_report.md`. Token-mean checkpoint 250 remains the comparison adapter.

## Objective

For one accumulation window, with example \(i\) having \(T_i\) shifted supervised tokens and mean token loss \(\mathrm{mean}_i\):

\[
L = \frac{\sum_i T_i^{0.5} \,\mathrm{mean}_i}{\sum_i T_i^{0.5}}
\]

`host_finetune.sqrt_length_loss` is the reference. Alpha 1 on the same 4,000 visits is the completed run: articles 68.6%, continuations 20.2%, openings 7.6%, LinkedIn 2.6%, X 1.1%. Alpha 0.5 moves those shares to 57.7%, 18.4%, 14.3%, 4.8%, and 4.8%. Every target token stays in its example mean. No document is truncated, summarized, rewritten, or dropped.

## What stays frozen

The visit order is `proposed_exposure_plan.jsonl`, sha256 `0d15f7ff20d5adb1f41fe51a731e12100d0d9d13091da42856a90dab475f2d17`. Fresh rank-16 adapter on `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379`. Do not load checkpoint 250. NF4, alpha 32, dropout 0, the seven projections, AdamW 8-bit, learning rate `1e-4`, cosine, warmup 8 steps, clip 0.3, microbatch 1, accumulation 16, 250 steps, seeds 42 and 298, canonical chat, cuDNN SDPA, context 16,384, no packing. Segment-006 checkpoint rules stay: save every 25, `save_total_limit` 3, a separate best copy, canonical `target_modules` order, and the exact-restore checks. Do not edit `experiments/EXP-20261111-010-multitask-training/`.

Training windows use the square-root reduction. Logged evaluation loss stays token-mean so its scale still matches the short/medium validation rows. That number does not select the checkpoint.

## Accumulation

`Trainer.training_step` in the installed transformers 5.5 divides by the accumulation-step count only when `num_items_in_batch` is missing or the model does not accept loss kwargs. Segment-006 already runs the other branch: one item count is supplied and the extra division stays off.

That shared item count is the window's token total. Using it as the divisor is token-mean loss. Square-root loss needs a different divisor on every microbatch, \(\sqrt{T_i}\sum_j\sqrt{T_j}\). `get_batch_samples` sees all 16 examples before any backward, so the window denominator can be fixed first. Each `compute_loss` then returns

\[
\frac{T_i^{-0.5}\sum_t \ell_{i,t}}{\sum_j T_j^{0.5}}
\]

and must not divide by 16 again. Summing the 16 backward passes equals the gradient of \(L\). Leaving the square-root factor off the denominator keeps the direction and multiplies the effective learning rate by \(\sum_j\sqrt{T_j}\), which changes from window to window. There is no blocker in the current accumulation setup. The CPU tests reject the shared-divisor reduction, the unnormalized sum, the extra division by 16, and token-mean gradients.

The future worker asserts, before the first update, that `model_accepts_loss_kwargs` is true and that the supplied item count still equals the window token count. \(T_i\) is the shifted label count, the same count Segment-006 already checks.

## Comparison

After approval, generate only the new adapter on the frozen EXP-20261112-001 suite, sha256 `632736d2…`. Decoding stays temperature 0.7, top-p 0.9, repetition penalty 1.15, seed 42, retrieval off. Do not add the leading length sentence from EXP-20261112-002. Do not regenerate base, relabel, or checkpoint 250. October metric definitions stay put. Score writing quality only if calibration and the injection check both pass. Report the repeated X prompt and the repeated LinkedIn prompt once each.

Success: on the distinct article and opening prompts, style distance and perspective distance against checkpoint 250 do not move away from the author with a paired interval that excludes zero, and copy failures stay at zero. Failure: either distance gets worse with an interval that excludes zero, or article early stops move back toward the relabel rate of 0.75. A null on six titles means this suite cannot see a moderate reweight. It is not a reason to add steps. Short-form movement is descriptive. Generic social topics can absorb extra weight without following a new topic.

## Resources

Sequences are unchanged, so the memory shape matches Segment-006: about 15,623 MiB of 16,303 MiB and roughly 680 MiB of headroom on the long articles. The last segment sustained about 712 supervised tokens per second. Budget two to four hours of wall clock for 250 steps plus the 24 new generations. Keep the Segment-006 monitor and the recoverable three-checkpoint policy. Do not repeat the attention, checkpoint-serialization, or context-feasibility investigations. Host RAM was the fragile resource last time; free it before a launch. This preparation did not measure a new RAM sample.

## Tests

`host_finetune\.venv\Scripts\python.exe -m pytest tests/test_sqrt_length_loss.py -q` passed 8 tests on 2026-11-13 before the run. The completed adapter is `adapter/checkpoint-250`.
