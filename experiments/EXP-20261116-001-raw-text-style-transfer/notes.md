# Raw-text style transfer

Question: can a LoRA trained by next-token loss on authentic Jason Lemkin blogs, on the non-instruct Llama 3.1 8B, improve author fidelity when that delta is added to the pinned instruct model, without losing instruction following, relative to checkpoint 250?

Checkpoint 250 stays. SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. This run did not load it.

## What was held fixed

The October 2026 evaluator, the 30-topic gold file, retrieval off, and the one-line prompt with budgets 768/320/160/768. Rank 16, alpha 32, dropout 0, the seven projections, NF4 double-quant BF16, AdamW 8-bit, learning rate 1e-4, cosine schedule, warmup ratio 0.03, grad norm 0.3, seed 42, batch 1, accumulation 16. One pass. Documents were not split or packed.

The comparison is not a controlled test of raw-text loss against instruction loss. The initialization, objective, dataset, token exposure, and schedule all differ from checkpoint 250.

## Preflight

The local non-instruct weights are `meta-llama/Llama-3.1-8B` revision `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`. All 291 tensor names and shapes match `meta-llama/Llama-3.1-8B-Instruct` revision `0e9e39f249a16976918f6564b8830bc894c89659` and the local Unsloth BF16 instruct copy. Sampled weights differ from the instruct tensors and match between the Meta instruct shards and the Unsloth BF16 shards. The pinned runtime model remains `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`.

The base snapshot has no tokenizer files. The official instruct tokenizer, the pinned Unsloth tokenizer, and the project tokenizer encode the same probe ids. Vocabulary size is 128256. `<|end_of_text|>` is 128001, which is the base model's EOS. `<|eot_id|>` is 128009 and was not used as the document delimiter.

StyleAdaptedLM section 3.4 writes `W_merged = W_instruct + W(style|base)`, where the second term is the LoRA update. Applying that adapter at inference is the same sum. A stored full-precision merge was not required. A smoke adapter with a nonzero B changed instruct logits by 0.625 when enabled. No model was downloaded.

## Data

Source: the EXP-20261111-007 admitted-document ledger. Train blogs only. Bodies only, with `<|begin_of_text|>` and `<|end_of_text|>` added. No title line, role, or style tag. The paper's `[[source]]` tag was not added: this is one author, and the request excluded synthetic labels.

Excluded session roundups: `blog:2126`, `blog:2998`, and three further title matches whose primary prose is a list of other people's sessions: `blog:2409`, `blog:3055`, `blog:3356`. Admitted set: 1,637 documents, 2,094,318 tokens, longest 13,433. None exceeded 16,384. The last optimizer step covers the remainder of 5 documents.

## Training

The reported adapter is a fresh run, not a resume. SHA-256 `0c441f6933b65a7397e0877c31513872ba389cb0854cd70eaf4803a8c9ec846f`. 103 optimizer steps, 2,293 seconds. Every sequence token was in a microbatch once (2,094,318). Minimum available RAM was 1.105 GB. GPU peak allocated was 9.38 GiB. cuDNN SDPA was selected because the default math kernel does not fit a long sequence on this GPU. The fused cross-entropy chunk target was fixed at 1.5 GB so a long article could not request a 3 GB logit chunk.

An earlier attempt reached step 56 and stopped on that logit allocation. A resume from checkpoint 50 repeated six windows, so that adapter was archived under `raw/repeated_window_run/` and is not the result.

## Transfer

The LoRA file was copied and its config base path was pointed at the pinned NF4 instruct snapshot. The tensor bytes were not changed. All seven modules are present, all 224 B matrices are nonzero, and disabling the adapter changes the next-token logits (max absolute difference 3.375). Generation uses the instruct chat template. The instruct `model.safetensors` hash and checkpoint 250 were unchanged. This is an adapter-applied instruct model, not a physically merged weight file.

## Scores

Lower style and perspective distances are closer to the author. Differences are style minus checkpoint 250 unless noted. Intervals are 95 percent paired bootstrap intervals.

| Comparison | Mean difference | Interval |
| --- | ---: | --- |
| Style distance, blogs + LinkedIn + X | +0.368 | [+0.318, +0.416] |
| Blog style | +0.934 | [+0.814, +1.055] |
| LinkedIn style | +0.211 | [+0.157, +0.268] |
| X style | −0.040 | [−0.086, +0.002] |
| Perspective, same three formats | +0.254 | [+0.152, +0.352] |
| Fixed-length style, first 100 words | +0.476 | [+0.367, +0.596] |
| Task adherence, all four formats | +0.027 | [+0.012, +0.042] |
| Completion | +0.333 | [+0.258, +0.400] |
| Word count | −25.6 | [−41.2, −9.3] |

Format pass and copy pass did not change. Copy failures were zero on the new arms. Calibrated writing quality was higher (+0.533, interval excludes zero). Against the unmodified instruct model, pooled style distance was −0.023 and the interval [−0.084, +0.038] includes zero.

The style model is farther from the author on the full text and on the first 100 words, while its blogs are shorter. The fidelity loss is not a length artifact. Instruction following did not collapse. Checkpoint 250 remains the retained adapter.

A negative result does not show that raw-text adaptation cannot work. It does not justify adding social posts to this method. The 30-topic file still has the known gold-family exposure from TASK-002.
