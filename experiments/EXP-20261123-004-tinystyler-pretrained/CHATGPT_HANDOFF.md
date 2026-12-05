# TinyStyler inference handoff

## What ran

`EXP-20261123-004-tinystyler-pretrained` loaded the authors' two weight files without executing `tinystyler.py`. Standard SHA-256 `8b60d2c32bb46fc0ffe3329a48c3664a794f1c195257365d5dc3753732ea6acd`. Similarity SHA-256 `4e1539f2b9129318f7037554fbdd8c95d9f30351f0a81987210043e7ebf2376a`. Projection shape is `(1024, 768)`. Style examples are train ids `blog:1159`, `blog:1593`, `blog:1985`, `blog:241`, and `blog:282`.

Six frozen source passages were rewritten by both checkpoints and by a greedy Llama prompt. October style means: original 2.529, prompt 4.077, TinyStyler 1.634, TinyStyler-Sim 1.744. The reading finds added facts in every TinyStyler output, including 20-24 months, an Art Museum, New York City, and a reversed marsh cause. No checkpoint-250 pipeline was run. No adapter was trained.

## EDITORS

The Unsloth forward still skips the hook. A Transformers and PEFT load of the same NF4 snapshot runs the hook: strength 0 is exact, strength 1 changes logits by 0.578, and both LoRA factors receive gradients. Peak allocated memory was 5,618 MiB. The neutral-data audit is still failed, so no diagnostic adapter was trained.

## Next executable experiment

No workstation training job is ready. AuthorMix, DPO, RAFT, ASTRAPOP, and critique-post-edit still lack their data. Do not fine-tune TinyStyler on the rejected paraphrases, and do not treat the style-distance drop as a factual result.
