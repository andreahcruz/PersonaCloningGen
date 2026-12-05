# Method fidelity

## StyleAdaptedLM

The paper trains a LoRA on a pretrained base model with a style identifier in the completion text, freezes the base weights, and adds that delta to a separate instruction model. Applying the adapter at inference is that sum. A stored unquantized merge is not required.

`EXP-20261116-001` and `002` already did the base-model next-token LoRA and the instruct application. They omitted the identifier. `002` also mixed LinkedIn and X with the blogs. Those runs are not this experiment.

`EXP-20261122-008` uses the same 1,637 train blogs, rank 16, alpha 32, learning rate 1e-4, cosine schedule, and 103 steps as the blog-only run. The only training change is the prefix `Blog post written by [[Jason Lemkin]].` after the beginning-of-text token. The base is the cached Llama 3.1 8B, loaded in NF4. The delta is applied to `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. Inference uses the frozen title line and does not add the identifier.

This is a model-adapted implementation. The paper's rank, learning rate, and schedule were not recovered from the local extract. The paper also evaluated GPT-4o-written scenarios. The local comparison uses the existing development titles. The paper's Llama 3.1 runs were not this 4-bit Unsloth snapshot.

## Not claimed

TinyStyler, EDITORS, AuthorMix, RAFT, ASTRAPOP, DPO, and Critique-Post-Edit were not implemented in this batch. The Colab assignments, CharacterBot, and CharLoRA were not continued.
