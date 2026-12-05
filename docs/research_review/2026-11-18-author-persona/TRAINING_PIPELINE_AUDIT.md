# Training pipeline audit

Review date: 2026-11-18. Scope: the code path that produced checkpoint 250 (`11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`) and the later SFT workers that reused it. This is a read of the implementation. It is not a claim that the recipe is optimal.

## What actually trained checkpoint 250

Verified. The retained adapter is the step-250 save from `experiments/EXP-20261111-010-multitask-training/continuations/segment-006`. The handoff and `docs/project/tasks.json` record 150 new optimizer steps in that segment, 1,763,553 new supervised tokens, and 2,986,457 cumulative supervised tokens. Validation losses on the 16-row eval set were 2.8804, 2.7777, 2.7225, 2.7068, and 2.7042 at steps 50, 100, 150, 200, and 250.

The worker is `experiments/EXP-20261111-010-multitask-training/config/worker.py`. It does not call an unconfigured `python -m host_finetune.finetune`. It loads `host_finetune.finetune`, then replaces the dataset, the sampler, the loss-denominator check, and the checkpoint policy.

Executed visits in `config/execution_dataset.jsonl`: 4,000 train rows and 16 validation rows. Train task counts are 1,600 `complete_article`, 800 `opening`, 600 `continuation`, 1,000 `complete_short`. Sources are 3,000 blog, 700 X, 300 LinkedIn. `experiments/EXP-20261113-001-sqrt-length-loss/final_report.md` records the token-mean shares on this same plan: articles 68.6%, continuations 20.2%, openings 7.6%, X 1.1%, LinkedIn 2.6%. Blog-derived supervision is 96.4% of the loss.

## Initialization and LoRA

Verified for the executed run. `host_finetune/config.py` defaults are rank 16, alpha 32, dropout 0, and the seven Llama projections `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`. `finetune.py` builds the adapter with `bias="none"` and `use_gradient_checkpointing="unsloth"`. The EXP-010 environment pins NF4, double quant, and bfloat16 compute. The worker refuses a quantization fallback.

`finetune.py` hardcodes `random_state=42` on the PEFT model and `seed: 42` in `SFTConfig`. The seed-43 reproduction changed that draw. `experiments/EXP-20261118-003-seed-reproduction/TRAINING_TRAJECTORY_COMPARISON.md` records a mean logged-loss gap of −0.0029 and a largest step gap of 0.010. Dropout is 0 and the visit order is sequential, so the seed mostly changes the LoRA initialization. That is a reproducibility result, not a search over rank, alpha, or target modules.

No later run changed rank or target modules. Rank is an untested lever. It is not, by itself, a promising one: the failures below moved data and schedule at fixed rank and still did not beat this adapter on the frozen style distance.

## Tokenization, template, and label mask

Verified on the checkpoint-250 contract, not merely on the library default.

`host_finetune/llama_chat_format.py` renders one user turn and one assistant turn with `apply_chat_template(..., add_generation_prompt=False)`. No project system message is passed. The same call with `add_generation_prompt=True` is what `host_finetune/compare_adapters.py` uses at generation. Training and the October generation path therefore share the tokenizer template, including whatever default system block that template inserts when the system role is omitted. A demo path that still calls the older `generate.py` route is a separate deployment mismatch (`docs/project/state.json`). It is not how the persona scores were produced.

`experiments/EXP-20261111-010-multitask-training/config/pilot_contract.py` checks, for every executed row, all of the following:

- one BOS and no second BOS
- sequence length at most 16,384, with no target truncation
- the assistant header occurs once
- labels are −100 up to the first assistant token and equal the input ids from there through the final `<|eot_id|>`
- the decoded supervised span, excluding the final EOT, equals `output.strip()`

`worker.py` checks each training microbatch against that contract and checks that the accumulation denominator equals the count of non-ignored labels after the causal shift (`labels[..., 1:] != -100`). `experiments/EXP-20261111-007-multitask-preparation-repair/metrics/loss_normalization.json` records a synthetic check that this installed reduction matches the token-weighted mean and does not match the example-weighted mean.

`host_finetune/gold_partition_audit.py` notes that a saved TRL `assistant_only_loss=False` flag is not the mask. The mask is the Unsloth `train_on_responses_only` wrapper in `finetune.py`. The EXP-010 contract above is the stronger evidence, because it checks ids rather than the flag.

This is not a confirmed masking bug. Prompt tokens are not in the loss. The final EOT is in the loss, once.

## What the EOT is attached to

Verified as a design choice with a plausible quality cost. It is not an off-by-one bug.

Complete articles and short posts supervise EOT after the cleaned source text. `experiments/EXP-20261114-001-corpus-repetition-audit/final_report.md` records that 919 of 1,642 eligible train blogs end on sentence punctuation and 723 end on the cleaned tail, including citations and related-link text. 144 of 1,642 have a "related" marker in the last 400 characters. The model is trained to treat those tails as the end of a turn.

Openings are different. `host_finetune/relabel_continuations.py` `render_instruction` asks for "only the opening section," and the target is a sentence-bounded prefix. The chat template still appends `<|eot_id|>`. 274 blogs are visited three times, so the same document teaches both "stop after the opening" and "continue to the tail" (`EXP-20261114-001`). Square-root reweighting, which raised the opening share from 7.6% to 14.3% of the loss, increased early stops on articles from 0/6 to 2/6 (`EXP-20261113-001` final report). That is consistent with opening EOT mattering, and it is too small a generation sample to prove it.

## Loss, accumulation, schedule, optimizer

Verified for the executed recipe.

- Microbatch 1, gradient accumulation 16, so one Adam update is 16 visits.
- The window loss is the mean over supervised tokens in those 16 visits, and `worker.py` asserts it is not divided by 16 again.
- Learning rate 1e-4, cosine, warmup ratio 0.03. The seed-43 log and the original log both start at learning rate 0 and end at 4.21e-9 (`EXP-20261118-003` trajectory note).
- Gradient clip `max_grad_norm=0.3` in `finetune.py`. Segment-003 recorded a post-clip norm of 0.299 at step 126. One step at the ceiling does not show that every step is clipped. Clipping saturation was not audited across the 250 logs in this review. Status: plausible, not confirmed.
- Optimizer in the long-context runs is AdamW 8-bit. The library default in `config.py` is `paged_adamw_8bit`. The executed EXP-010 environment is the authority for checkpoint 250, not the library default.
- Packing is off for this run. `finetune.py` disables packing when `MAX_SEQ_LENGTH < 1024`, and the worker tokenizes to 16,384. The library default `PACKING=1` and `MAX_SEQ_LENGTH=512` would not reproduce checkpoint 250.
- Sampler is `SequentialSampler` (`worker.py`). Visit order is the file order, not a shuffle. Seed 43 kept that order (`EXP-20261118-003`).
- There is no sample-repetition bug inside one pass: the cursor walks the 4,000 rows once. Repetition that does exist is intentional multi-task coverage of the same blog (article, opening, continuation).

## Validation and checkpoint choice

Verified limitation. The 16 validation rows are not long articles. `EXP-20261111-007` notes say no admitted validation document exceeds 2,048 chat tokens, and the longest admitted validation and test documents in that audit were 1,552 and 1,524 tokens. Eval loss fell from 2.880 to 2.704 and barely moved after step 200 (2.7068 to 2.7042). That curve cannot see whether article endings improved.

Checkpoint 250 was retained because it was the finished horizon of the authorized run, and later adapters failed pre-registered comparisons against it. It was not selected by a search over learning rates or by persona score during its own training. Later blog runs did select on persona scores among their own checkpoints (`EXP-20261118-001`, `EXP-20261118-002`). That is a different procedure, discussed in the evaluation audit.

## Resume

Verified operational fact, not a silent weight bug. The original process did not train 250 steps in one shot. Unsaved steps after checkpoint 50 were dropped. Segment-004 and segment-005 failed closed on checkpoint serialization (`save_total_limit` and PEFT `target_modules` set order). Segment-006 completed step 250 and the reloaded adapter matched the recorded hash. Seed 43 also stopped for host RAM and resumed from optimizer state. The trajectory note says those resumes restored the adapter, optimizer, scheduler, and RNG.

Host RAM, not the loss math, is the fragile resource. Later notes record stops at well under 1 GiB available (`EXP-20261118-001` reached 181 MiB; `EXP-20261116-003` describes host RAM falling on a 13,494-token window while GPU memory was still free after cache release).

## Confirmed defects versus footguns

Confirmed implementation defect in the checkpoint-250 mask, shift, EOT count, or token-mean reduction: none found. The worker asserts those invariants per batch.

Confirmed footgun, not the executed bug: `python -m host_finetune.finetune` with library defaults uses a different batch, accumulation, sequence cap, packing default, optimizer default, and hardcoded seed 42. Reproducing checkpoint 250 requires the EXP-010 worker and its environment file.

Plausible, not confirmed as a bug:

- Interior EOT on opening targets teaches an early stop. The square-root run is the supporting observation. The article-cap behavior of checkpoint 250 itself (often hitting the generation ceiling rather than stopping early) cuts against the claim that the model only learned to stop.
- Training on citation and related-link tails teaches those strings as legitimate endings. That is in the data contract, and the citation audit shows the model also emits links that are not in the prompted source (`EXP-20261117-008`).
- A saturated gradient clip would shrink the effective step size. One logged norm at 0.299 is not enough.

## What this audit does not show

A clean training implementation can still optimize the wrong objective. The next files argue that title-to-article cross-entropy and a surface style distance are that problem. Fixing neither requires a change to the mask.
