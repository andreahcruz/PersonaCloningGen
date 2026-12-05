# FT-ATTN-01 — Blackwell native attention diagnosis

Experiment EXP-20261110-005-blackwell-attention. Native cuDNN SDPA tensor forward/backward VERIFIED. Whole-model ladder NOT ATTEMPTED because final model-loading RAM gate failed. No production package changes.

## Confirmed dispatch failure

1. Installed Unsloth attention_dispatch.py explicitly disables Xformers when compute capability major>=12. The device is sm120. Its installed-package banner does not establish Xformers kernel eligibility.
2. The PyTorch2.10.0+cu128 Windows wheel reports is_flash_attention_available=False. Forced FLASH_ATTENTION fails with "Torch was not compiled with flash attention" and "No available kernel. Aborting execution." This is a build limitation, not proof sm120 cannot run efficient attention.
3. Forced EFFICIENT_ATTENTION rejects native Llama GQA (Q32 heads, K/V8) with a same-num_heads eligibility warning. Repeating K/V heads explicitly to32 allows efficient-attention forward/backward. Head repetition preserves GQA algebra but is an alternative with additional KV memory; not activated in training.
4. cuDNN SDPA IS eligible for these native-GQA tensors and passes forced forward/backward, for both explicit causal boolean mask and is_causal=True without a mask.
5. In this installation default priority IDs are [1,2,0,3,4]: Flash, efficient, MATH, cuDNN, overrideable. All four backend-enable flags are true. Isolated default execution selects math BEFORE the eligible cuDNN path. This is reproduced both before and after importing Unsloth, without any model weights. Thus missing Flash+GQA-rejected efficient+math-before-cuDNN explains the default math selection. It is not solely Windows hardware support, an unavailable cuDNN binary, or an Unsloth import disabling the flag.

Actual prior Llama path reshapes BF16 Q/K/V from [1,L,H,128] to [1,H,L,128] by transpose. It sends GQA enable_gqa=True to SDPA. Probe tensors reproduce head counts, dtype, requires_grad and transposed layout; exact strides/shapes are retained in metrics/native_probes.json. The explicit mask is boolean [1,1,512,512] lower-triangular, is_causal=False; the equivalent no-mask case uses is_causal=True. Original dispatcher can normalize masks to this form. The actual prior model forward was profiled as math SDPA; new probes reproduce the selection on representative tensors, not a new full Llama forward.

## Backend results (length512, BF16, head dimension128)

- FLASH_ATTENTION: REJECTED in all3 forms (explicit causal mask/native GQA; causal flag/native GQA; expanded KV).
- EFFICIENT_ATTENTION: REJECTED in2 native-GQA forms; PASS with explicitly repeated K/V heads.
- CUDNN_ATTENTION: PASS in all3 forms, including original GQA and explicit causal mask.

Every PASS requires finite nonzero Q/K/V gradients, output relative RMS error<0.02 and gradient relative RMS error<0.05 against independently computed math SDPA, plus a separate profiler capture with no math fallback. Observed cuDNN relative output RMS approximately0.0020 and gradient RMS approximately0.0022–0.0035. Maximum output absolute error0.015625 for native GQA. These are numerical tolerance checks, not bitwise equivalence.

cuDNN profiles contain aten::_scaled_dot_product_cudnn_attention, aten::_cudnn_attention_backward and cuDNN fused forward/backward CUDA kernels. Efficient-expanded profiles contain aten::_scaled_dot_product_efficient_attention and CUTLASS FMHA forward/backward kernels. Exact names/rejections/warnings are in metrics/native_probes.json and raw/probe.log. Native default profiles contain aten::_scaled_dot_product_attention_math in both import conditions (metrics/default_dispatch.json).

Separate unprofiled and profiled passes were used; no model memory-limit test ran concurrently. Native-GQA cuDNN unprofiled single cold forward/backward took1001.53ms with explicit mask and524.07ms with causal flag. Observed allocated/reserved peaks77.06/236MiB and76.31/236MiB respectively. These include reference outputs/gradient clones and cold cuDNN plan initialization and are NOT steady-state training throughput. Profiled allocated peaks were67.06/66.31MiB, but reference clones were already released; those unequal live allocations prevent using the difference as an isolated profiler-overhead estimate. No speedup claim is made from these cold passes.

## Candidate and production preservation

config/candidate.py provides a process-scoped native_cudnn_attention context using public torch.nn.attention.sdpa_kernel(SDPBackend.CUDNN_ATTENTION). It changes only backend eligibility in that scope; Q/K/V, strides, scale, dropout, mask, is_causal and GQA are passed unchanged. Unsupported calls must raise, not silently fall back to math. CPU tests confirm only cuDNN enabled within scope and all flags restored after normal exit or exception; no CUDA initialization for that CPU test.

No production installed file, model, LoRA rank/alpha/targets, quantization, precision, optimizer, source/split, or canonical masking was changed. No packages downloaded or installed; no binary wheels introduced. The existing PyTorch/cuDNN implementation supplies the verified candidate. It is not yet wired into or validated on a new full-model training run.

## Existing optimization evidence

Canonical-chat.v1 actual CUDA IDs/labels/masks and final Seq2Seq collator were verified in EXP-004. Response-only masking replaces the initially auto-enabled padding-free collator; args.padding_free=True is stale evidence of runtime collation. Microbatch1 contains a single document, so there is no cross-document attention boundary; dense causal semantics remain required.

The previous baseline profile includes UnslothFusedLoss/UnslothFusedLossBackward and aten::cross_entropy_loss; installed Llama forward calls unsloth_fused_ce_loss and returns EMPTY_LOGITS. This supports actual fused-loss execution. The 0.5GB CE target is not a cap on whole-model memory.

Checkpointing is requested as "unsloth" in the unchanged config, but the previous profile lacks checkpoint/recompute event names. Its200 CPU buffers total50MiB, matching installed preallocation. Active CPU transfers/recomputation were NOT proved. Inspecting actual per-layer flags and grad-enabled/no-grad repeated forwards, and counting offload transfers, requires a future model run; do not infer optimization activity from configuration or preallocated buffers alone.

Previous model memory evidence remains: base/pretrain allocation about5.92 decimalGB; successful512 run peaks9.394GiB allocated/9.656GiB reserved and11.30GiB sampled total device use. Math intermediates retain float32 for half/BF16 per PyTorch documentation, supporting quadratic attention pressure. The2043-token OOM reported13.41GiB allocated with only53.67MiB cached-but-unallocated, so caching fragmentation alone is not a supported explanation. Device-wide totals include external/display/runtime allocations; WDDM does not supply reliable per-process attribution here. The previous OOM was profiled; its unprofiled equivalent has NOT been retested.

## Model gate and context outcomes

No Python training/evaluation processes were active. GPU memory remained adequate (~1562/16303MiB used at final check). Final available RAM16447216KiB=15.6853GiB, below the established16GiB model-loading gate. No model was loaded; no unrelated application was terminated. Tensor probes used the runtime4GiB available-RAM floor and no model weights. raw/model_gate.json records the blocker.

512,2048,4096,8192,16384 for the NEW cuDNN model candidate: all INCONCLUSIVE/not attempted due to initial RAM gate. No new training tokens/sec, optimizer timing, model VRAM peak, validation or adapter reload results exist. Longest model sequence remains the historical508-token passing baseline in EXP-004; tensor512 success does not increase model context capacity.

Historical CPU fit estimate at configured512 is21400/24235 written documents, with2835 exceeding512. This is not new cuDNN coverage or a claim every fit document was tested.8K and16K whole-document feasibility remain UNVERIFIED.

## Alternatives and recommendation

Priority1: the native cuDNN candidate requires NO dependency changes and has actual forward/backward kernel evidence. When available RAM again exceeds16GiB, use a new registered model experiment with unprofiled canonical correctness/performance stages, preserving all established model settings and safety limits. Wrap only that process's execution in native_cudnn_attention, log backend flags and actual SDPA tensor metadata, verify actual fused operators in a separately bounded small profiler run, verify per-layer checkpoint/recompute/offload behavior, then run512->2048->4096->8192->16384, stopping on failure. No full-corpus run is recommended before this passes.

Priority2: existing Triton is present but import availability is not training-attention verification. No custom Triton attention was introduced because a native candidate already passed. Priority3: official FlashAttention repository documents Linux as the primary installation platform and Windows compilation as requiring more testing; FlashAttention4 now has Blackwell-oriented implementation, but that does not certify this exact sm120/Windows stack. No third-party binary wheels were installed. Priority4: if native cuDNN fails full-model tests, a separate WSL2/Linux environment is a supported installation route in Unsloth documentation. Any such environment must get its own pinned package/source hashes and forward/backward tests. Neither alternative was installed or measured here.

Official references: https://docs.pytorch.org/docs/2.10/generated/torch.nn.functional.scaled_dot_product_attention.html (supported backend selection, numerical differences, float32 math intermediates; its GQA support note does not list cuDNN, so our local success is empirical version-specific compatibility); https://github.com/Dao-AILab/flash-attention (official installation/hardware scope); https://unsloth.ai/docs/get-started/install/windows-installation (WSL option).

All265 protected historical files unchanged. Project/manifest checks pass with two existing warnings. No full training, deployment, commits or production environment changes.
