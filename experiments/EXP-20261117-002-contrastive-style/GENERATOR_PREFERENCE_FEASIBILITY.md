# Could these pairs train the generator?

No. The four stages stay separate, and this run clears none of the later ones.

1. A classifier of authentic text versus these neutral rewrites was not trained. The frozen gate requires 60 suitable pairs and 12 held-out suitable pairs. The file has 15 and 4.
2. A reranker for checkpoint-250 drafts was not built. The rerank gate required a held-out balanced accuracy of at least 0.70 and a second rewriter at or above 0.65. There is no classifier to test, and no second rewriter was run.
3. A preference pair needs one prompt and two completions that answer it with the same content. These rows are a passage and a paraphrase. They do not share a user prompt. Turning them into a prompt would mean showing the model the content, which is the answer, or hiding the content and then the two sides are no longer matched.
4. DPO, ORPO, PPO, and further supervised fine-tuning were not run. Checkpoint 250 and the expanded adapter were not modified.

Earlier title-matched drafts already failed as preference data because the facts diverged. These rewrites keep length and often keep facts, and they still keep long stretches of the original sentences. A preference update on them would reward or punish copied phrases and any number the rewriter changed.

A later preference run on the RTX 5070 Ti would also be a full generator update. The 16 GB card has fit 4-bit Llama 3.1 8B LoRA training only with the memory controls used in EXP-20261116-003, and that run was stopped once for host RAM. There is no suitable pair file that would justify spending that training. The local 14B rewriter used here is a separate model and is not a reward model for the generator.
