# Implementation feasibility

The paper’s mechanism can be run on this machine. The adaptations are the model, the neutral writer, the pair cap, and the separate checkpoint-250 direction.

## Backend

Unsloth 2026.5.2 loads the pinned 4-bit Llama 3.1 8B Instruct snapshot and checkpoint 250 with `local_files_only=True`. Flash Attention 2 is broken in this environment, so Unsloth uses Xformers. Extraction uses `use_cache=False` and reads the last-token hidden state at layers 15 and 23. A normal forward hook does not run during Unsloth cached decode: that path calls attention and the MLP directly and never enters the decoder-layer module. The decode function closed over by Unsloth’s causal forward is replaced, in this process only, with the same loop plus the equation-11 addition after the chosen layer’s residual. A short greedy check produced the same 8 tokens at alpha 0 as the original Unsloth function, and a different continuation at alpha 1.0 on layer 15, with 7 additions for 8 new tokens. The prompt prefill is unchanged. A steered generation aborts unless the addition count is the new-token count or one less.

Checkpoint 250 was not written. Its adapter hash was checked before extraction and remained `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

## Directions

Mean difference, 21 pairs, dimension 4096, not normalized.

| Model | Layer | L2 norm | Mean absolute activation | Mean absolute vector |
| --- | ---: | ---: | ---: | ---: |
| Base | 15 | 4.562 | 0.119 | 0.0465 |
| Base | 23 | 10.939 | 0.275 | 0.113 |
| Checkpoint 250 | 15 | 4.822 | 0.127 | 0.0494 |
| Checkpoint 250 | 23 | 12.763 | 0.311 | 0.133 |

At alpha 1.0 the added vector is smaller than the typical absolute activation, so the predeclared strengths are not an obvious overflow. They were not rescaled after this measurement.

## What is not the paper

The neutral writer is the same base model, not GPT-3.5. Appendix C.2 says a Llama-2-7B neutral writer still works. Pair texts are length-matched and capped at 400 words. Only two layers and two strengths are tested. Scoring is the frozen October suite, not ROUGE-L or METEOR. Logistic regression, PCA, and the all-token injection ablation are not run.
