# Direct-initialization audit

No existing run trains authentic-article DPO from unmodified Llama.

The pinned model is `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`, snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. Every authentic DPO manifest starts the trainable policy at checkpoint 250 and freezes that same adapter as the reference.

| Run | Initial policy | Frozen reference | Chosen text | Rejected text | Rejection generator |
| --- | --- | --- | --- | --- | --- |
| EXP-20261124-001 | checkpoint 250 | checkpoint 250 | 12 authentic articles | base-model drafts in `pairs_base.jsonl` | unmodified Llama, adapter not loaded |
| EXP-20261125-001 | checkpoint 250 | checkpoint 250 | same articles | checkpoint-250 drafts | checkpoint 250 |
| EXP-20261125-002 | checkpoint 250 | checkpoint 250 | 32 authentic articles | base-model drafts | unmodified Llama |
| EXP-20261126-002 through 007 | checkpoint 250 | checkpoint 250 | the original 12, or a constructed variant | the stored base-model strings | unmodified Llama, from the 001 file |

`generate_rejected.py` in EXP-20261124-001 has two arms. `base` loads the pinned snapshot with no adapter. `checkpoint250` loads the adapter. Training then used only `pairs_base.jsonl`. The model that wrote the rejected strings is unmodified Llama. The model that was updated is checkpoint 250. Those are different models.

A continued-SFT adapter was trained in the same 001 run from checkpoint 250 on the chosen articles. It is not a fresh-LoRA DPO run. Literature pilots that initialize a fresh LoRA, including EXP-20261125-012, do not use these 12 authentic-versus-base preference triples.

The rejected responses can be reused. The training run cannot. Direct DPO is a new run: fresh rank-16 LoRA, seed 298 declared in `DECLARED_BEFORE_JUDGMENT.json` before training, reference equal to the pinned snapshot with the adapter disabled.

The 1e-3 absolute gradient test and the 0.01 relative-L2 gate from EXP-20261126-007 stay failed. The optimized 896-token control matched the eager replay's step-24 development drafts. That match does not make the gradients equivalent.
