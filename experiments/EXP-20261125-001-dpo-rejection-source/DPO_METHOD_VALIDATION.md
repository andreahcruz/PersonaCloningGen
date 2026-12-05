# DPO method validation

The adapters below were hashed again and still match the recorded values. Nothing in this check rewrote them.

| Model | Identity |
| --- | --- |
| Base-rejection DPO | `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025` |
| Continued SFT | `e9b6905c01ec7f48103febf65367fcabd173015059c90c98d70b014969917fdc` |
| Checkpoint 250 weights | `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` |

The checkpoint identity is the SHA-256 of `adapter_model.safetensors`. A hash of the whole checkpoint directory also includes the optimizer state and is a different value.

## Training setup in EXP-20261124-001

The policy initializes from a saved copy of checkpoint 250. That adapter is rank 16, alpha 32, dropout 0, and targets the attention and MLP projections. DPO does not create a new LoRA. The reference policy is that same frozen adapter. Its completion log probabilities were cached before any update. At step 0, with the policy still in eval mode, both chosen and rejected log probabilities matched the cache with difference 0.0.

The loss is `-log sigmoid(beta * ((log p_policy(y+) - log p_ref(y+)) - (log p_policy(y-) - log p_ref(y-))))` with beta 0.1. The sum includes completion tokens only. The prompt is the chat-formatted title instruction. Each completion is truncated so the prompt plus completion is at most 896 tokens. The prompt itself is kept.

The optimizer is AdamW at learning rate 5e-6. Only the learning rate was set, so the library default weight decay of 0.01 applies. There are 24 steps and 12 pairs, so each pair is used twice. The first gradient norm was 108.65 and the watched weight moved. Reloading the saved adapter matched that weight. The final loss was about 0, which is a fit to these 12 truncated pairs.

The continued-SFT control uses the same initialization, the same 12 authentic articles, the same learning rate, the same AdamW default, and the same 24 steps. Its labels mask the prompt. It does not use the rejected answers. The remaining budget difference is that each DPO step backpropagates through two sequences and each SFT step backpropagates through one. The optimizer step count is the same.

TinyStyler author-specific training has not been run. The latest TinyStyler handoff is still the pretrained inference experiment.
