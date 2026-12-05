# Inference reproducibility

The proposed route uses the direct Llama-3 chat template. This audit checks whether that template is the one that was trained and the one that was evaluated. No adapter was modified. The pass 2 directory hash remained `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a` when the diagnostic generator loaded it.

The comparison is in `metrics/token_paths.json`. The tokenizer is the pinned `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. The probe instruction is the retention X request. Weights were not loaded for the token comparison.

## What differs

On this instruction, `apply_chat_template(..., tokenize=True)` produces 54 tokens and the prefix `128000, 128006, 9125, 128007`. Rendering the template to text and calling the tokenizer with `add_special_tokens=False` produces the same 54 ids. That is the pass 2 training pack in `experiments/EXP-20261126-006-dpo-memory-optimization/config/probe.py`, and it is the DPO step 735 training pack, which calls `apply_chat_template` with `tokenize=True`.

Rendering the template and then calling the tokenizer with the default `add_special_tokens=True` produces 55 tokens. The prefix is `128000, 128000, 128006, 9125`. The rendered string already contains the beginning-of-sequence token, and the default tokenizer call adds a second one. That is the historical evaluation path in `generate_multitask_eval.py` and in `experiments/EXP-20261130-001-inference-closeout/config/run_closeout.py`.

The tournament screen already measured the behavioral result for pass 2. On the direct template the screen could finish blogs, LinkedIn posts, and one X post. On the closeout template the same four X posts all exceeded 280 characters, and fewer blogs and LinkedIn posts finished. Confirmation was generated only on the direct template. DPO step 735 was not evaluated on the legacy path. Its training pack matches the direct ids.

The local `generation_config.json` lists end-of-sequence ids `128001, 128008, 128009`. The tournament passes `{128009, 128001}` plus the tokenizer end id, which is `128009`. It does not pass `128008`. The closeout script passes `model.generation_config.eos_token_id`, which includes `128008`. The proposed path keeps the tournament set.

## What is the same

Temperature 0.7, top-p 0.9, and repetition penalty 1.15 are the arguments passed to `model.generate` on the direct path and on the historical path. The penalty is the Transformers implementation. There is no second, custom penalty. Sampling is on. Generation stops at a natural end-of-sequence id from the set above, or at the token ceiling. Nothing in the proposed path truncates a draft to 280 or 3,000 characters.

The user instruction is the user turn. The diagnostic and the tournament do not drop it when a system note is added. The shortened string used for retrieval is a search query, not a replacement for that user turn.

The total budget on the proposed path is 4,096 tokens. The output budget is 4,096 minus the prompt. The older multitask evaluator used a new-token cap of 2,008 inside an 8,192-token window. Those are different budgets. The numbers in DEC-046 were produced under the 4,096 policy. Reproducing them requires that policy.

The demo backend was not the path that produced the tournament drafts. "Operational pass 2" in this audit means the historical multitask and closeout scripts.

## What is frozen

| Adapter | Path that matches the evaluated drafts | Path that does not |
| --- | --- | --- |
| Pass 2 | Direct template, one beginning-of-sequence token, tournament end-id set, 4,096 total | Historical closeout tokenization, which adds a second beginning-of-sequence token and can stop on `128008` |
| DPO step 735 | Direct template, the same end-id set, 4,096 total | The historical closeout path. It was not used for this adapter's measured drafts. |

No new matched generation was run. The token prefixes and the existing 12-prompt screen already separate the two pass 2 paths. Changing the proposed config to the historical tokenizer would change the system that was measured. The proposed file is unchanged on this point.
