# Joint curriculum plan

Written before the new adapter is trained. Pass 2 stays the operational adapter and is not the starting point.

The new run starts from `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec` with a new rank-16 LoRA. Rank 16, alpha 32, dropout 0, and the seven historical target modules are the initial architecture. The historical fresh-adapter rate is 1e-4 with a cosine schedule. The post-DPO rate 2e-6 is not assumed. A matched probe will compare 1e-4 with 2e-5 from the same initialization seed and stop if the higher rate erases a supplied figure before it has learned the persona.

The scale diagnostic on pass 2 comes first. Scales 0, 0.25, 0.5, 0.75, and 1.0 use `LoraLayer.set_scale`, which multiplies the saved alpha/rank scale and does not write the file. The panel is Ashwick Forge at $8.2 million versus $19.6 million, one topic-conditioned X post, and one ordinary blog. If a partial scale states the counterfactual ARR and stays within 0.05 blog style of scale 1, that result is recorded before any long training run.

The curriculum has six labeled kinds: authentic persona rows, topic-conditioned rows, target-derived content realization, general instruction rows, counterfactual writing, and distractor or missing-information rows. Realization rows are not described as retrieval. Evaluation companies are Brindle Harbor and Calden Row. They are excluded from training names. Vesper Lane, Ashwick Forge, Pellucid, Redcedar, and Northwind are also excluded.

Training visits round-robin the kinds so a blog does not own every update. Loss is the mean over supervised tokens in the accumulated step, so a long blog still contributes more tokens than a short fact row. Examples that do not fit the selected sequence ceiling are dropped, not truncated. The new candidate uses direct chat-template tokenization. Pass 2 evaluations keep the historical double-BOS path.

Budgets, before the runs: one optimizer step at 2,048, 3,072, and 4,096; 12-step learning-rate probes; a 40-step persona-only control; a joint run with checkpoints at 20, 40, and 80, extended only if step 40 still states a supplied counterfactual figure. Evaluation is the frozen 12-prompt panel on the base model, pass 2, and those checkpoints. No DPO and no reserved evaluation set.

The executed run differed from three sentences above. Loss was the mean of four per-example token means, not a single mean over every supervised token. The optimizer was torch AdamW at a constant 1e-4, not 8-bit AdamW with a cosine schedule. Step 40 did state the counterfactual ARR, and step 80 was not trained, because those drafts were the short training sentence. The result is DEC-041.
