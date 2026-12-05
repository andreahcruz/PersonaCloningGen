# EDITORS handoff

## Preserved results

`EXP-20261123-004` remains the pretrained TinyStyler inference. October style on six short passages moved from 2.529 to 1.634 and 1.744. Every output added or changed facts. Those scores are not compared with checkpoint 250's full-article scores.

The 96-module deflation path in this experiment still stands. Transformers and PEFT apply the hook. Strength 0 matches logits. Strength 1 changes them by 0.578. Unsloth's patched forward is not used for a training run.

## What this pass did

A non-generative claim pipeline copied source sentences and kept question marks, quotations, hedges, and causal markers. It did not call Llama or PEGASUS. The same eight documents failed. `blog:1389` turns "$2.7 Billion" into "7 Billion". Twenty of 64 kept statements still contain first person, `folks`, or an exclamation mark, and the others still use the author's wording.

## What did not run

No neutral corpus was accepted. No diagnostic LoRA, no learned subspace, and no four-arm ablation. Checkpoint 250 was not loaded.

## Blocker

The span-copying file stays rejected. `EXP-20261123-005` then ran the local Ollama Qwen2.5 14B Instruct model in two configurations. That reading also failed. The automated extraction branch is closed. A later corpus needs a human-verified rewrite of these eight documents. No adapter was trained.
