# Training manifest

No TinyStyler reconstruction run was started.

The published training setup remains Appendix A.1: `google/t5-v1_1-large`, a learned projection from 768 to the checkpoint’s `d_model` of 1024, learning rate `1e-5`, batch 16, accumulation 4, and 230,000 steps. The paper’s hidden-size figures of 512 and 412 do not match this checkpoint. That setup was not launched. The paraphrase audit accepted zero pairs, and the T5 weights were not fine-tuned. There is no checkpoint to resume.
