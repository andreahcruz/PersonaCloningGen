# Context-conditioned fine-tuning

Not justified, and not authorized. Do not start it from this panel.

## Why the current failures do not show a context-use failure

The blog failures of the added components are prompt and selection failures. Fine-tuning alone already ended on EOS, stayed closest to the useful style and topic result, and did not copy. The format profile and the style examples moved the writing away from the author. The full stack did not fit the reliable budget, so two of the three blog stacks were generated without the factual and LightRAG blocks. That is a context-budget defect. One 8-word overlap remains a copying defect in the retained text, not evidence that the model cannot read a well-built prompt.

The X failures are mostly the untrained topic slot. The historical placeholder, which is the only X instruction the adapter saw, ended on EOS for two of three titles and stayed shorter. The topic-conditioned instruction, which was not trained, usually wrote until the 256-token ceiling. Adding a format profile and a persona profile made two posts short, but one missed the topic and one moved far from the X style reference. The full stack raised topic coverage and still hit the ceiling. Those are instruction and combination results. They do not show that a short, relevant passage was present and ignored.

LinkedIn dense retrieval and LightRAG raised topic coverage separately. The pair of those two components lost the gain, while the larger stack kept it on this three-title panel and still truncated one post. That is an interaction among prompts, not a demonstrated inability to use context.

A training run would also risk the blog behavior that is already the best condition. The earlier integration pilot had the same pattern, and style movement by itself was not a reason to train.

## Reserved design, if a later measurement still fails

Run this only after a new authorized check in which the prompt is the historical or the selected application instruction, the supplied context fits the measured budget, the context is relevant, and the draft still ignores that context or still cannot stop an X post. Start from a preserved copy of multitask DPO pass 2. Do not overwrite the active adapter. Use supervised fine-tuning. Do not open another DPO campaign unless that SFT has already shown a context-use gain and a separate decision authorizes preferences.

The training rows should mix five kinds of input, with the authentic post as the target in every case:

- The original blog, opening, continuation, X, and LinkedIn instructions.
- Topic-conditioned X and LinkedIn instructions.
- The same instructions plus persona text, the empirical format profile, one same-medium style example, dense excerpts, or LightRAG notes.
- Full prompts that fit the budget after the same deduplication used in this campaign.
- Rows whose context is missing or irrelevant, so the target does not depend on copying the context.

Build the retrieval for those rows from train-owned material only. Exclude the target post and its duplicate family. Do not use the three development titles from this panel, the consumed 64-title panel, or the 376 reserved blog families as training or retrieval sources.

Sequence length starts at 2,048. This GPU's inference prefill at 6,144 tokens was already too slow and reserved memory above the card, and training holds more activation memory than inference. Move a probe to 4,096 only if one step stays inside the card with no shared-memory spill. Do not plan on 8,192 or on the old 16,384 training window for this machine.

Learning rate starts at 5e-7, the pass-2 DPO rate, and is not raised in the first run. Batch size is 1. The budget is a few hundred steps, not a multi-thousand-step campaign. Stop if blog style distance on the historical instruction rises by 0.05 or more against the untouched pass-2 adapter, if topic-conditioned X drafts get longer than the pass-2 baseline, if context rows start producing 8-word copies, or if the allocator spills. Validate on train-owned posts held out from the fitting set. Do not use a Qwen judge.

This file is a stop record and a reserved specification. It is not approval to train.
