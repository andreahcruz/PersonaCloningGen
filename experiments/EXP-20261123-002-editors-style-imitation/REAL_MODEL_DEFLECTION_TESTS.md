# Real-module deflation test

The seven synthetic CPU checks still stand. They do not show that a patched Unsloth forward uses the projection. No diagnostic adapter was trained. `metrics/real_module_smoke_basis.pt` is a random factor with the real query-projection shape. It is not a content subspace.

## What the NF4 module does

The tested module is `base_model.model.model.layers.0.self_attn.q_proj` on the pinned Llama 3.1 8B Instruct NF4 snapshot. Its LoRA factors are `(8, 4096)` and `(4096, 8)`. A fresh style `B` is all zeros, which is the style-imitation initialization. The SVD correctly refuses that zero factor. A separate random diagnostic `B` of the same shape produces a `(4096, 8)` basis and is not copied into the style adapter.

Calling the module directly:

- Strength 0 matches the unmodified output exactly.
- The deflated input’s component on the basis is 0.0069 in bfloat16.
- The output changes even though style `B` is zero, so the frozen NF4 weight sees the deflated input.
- `B` receives a gradient at the zero initialization. `A` receives one after `B` is nonzero. An Unsloth checkpointed backward also reaches `A` in that state.
- Saving and loading the basis restores the projection exactly.
- Peak allocated memory was 5,772 MiB.

## What the patched model forward does

With the same hook installed, `model.forward` logits are identical to the unhooked forward. The cached step is also identical to its unhooked step. The hook effect is 0. The direct module call and the patched model call are not the same path.

A cached token and a full forward already differ by 0.898 logit units with no hook. That difference is present with the hook as well, so it is not evidence that the hook changes the cache. Dropout 0.1 leaves Unsloth’s QKV patch unused. Dropout 0 patches 32 QKV layers, and the model forward still ignores the pre-hook.

Training and generation through this patched model would not apply the projection. No EDITORS training was started.

## Stock Transformers path

`config/test_transformers_forward.py` loads the same pinned NF4 snapshot with Transformers, PEFT, and bitsandbytes. It does not import Unsloth. All 96 query, key, and value modules receive the pre-hook. The hook ran 288 times, covering the full forward and the cached step.

Strength 0 matches the unhooked logits exactly. Strength 1 changes logits by 0.578 at the maximum absolute difference, while the style `B` factor is still zero, so the frozen base weights see the deflated input. Both LoRA factors receive gradients under gradient checkpointing. Peak allocated memory was 5,618 MiB. The saved basis reloads exactly. The basis is synthetic and is not a trained content subspace.

A one-token cached continuation already differs from the full forward by 0.805 without a hook and by 0.793 with the hook. That gap is not introduced by the projection. Cached generation still executes the hook.

