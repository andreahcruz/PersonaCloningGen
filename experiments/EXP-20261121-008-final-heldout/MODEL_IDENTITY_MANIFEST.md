# Model identity

| Arm | Weights | Adapter |
|---|---|---|
| Base | `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec` | none |
| Checkpoint 250 | The same snapshot, loaded from the adapter directory | `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` |

The snapshot path is the `base_model_name_or_path` recorded in the checkpoint-250 adapter config. The base load refuses a model that arrives with `peft_config`. The checkpoint load uses `load_adapter()`, which checks the adapter hash and refuses a missing snapshot.

Both arms use the same tokenizer chat template, the same frozen instruction on each row, and that row’s stored seed. No activation steering, retrieval, persona text, or format specification is applied.

This run does not promote either arm. Checkpoint 250 was already the selected adapter before these 32 titles were generated.
