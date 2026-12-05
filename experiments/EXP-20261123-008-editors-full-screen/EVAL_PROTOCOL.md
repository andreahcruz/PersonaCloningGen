# Full-length screen protocol

Written before generation.

The adapters in `EXP-20261123-007` are loaded and not rewritten. Checkpoint 250 is loaded read-only. The historical promotion rule is not applied and is not changed. This screen reports paired differences. It does not promote an adapter.

The task is the title instruction in the chat template, with temperature 0.7, top_p 0.9, repetition penalty 1.15, and 2008 new tokens. The 24 development titles are the only prompts. Confirmation topics and the 32-topic test are not used.

Arms are the pinned base, the base with the learned deflation hooks, the ordinary style adapter, the deflated style adapter, and checkpoint 250. Ordinary style and EDITORS use the same loader and the same prompt.
