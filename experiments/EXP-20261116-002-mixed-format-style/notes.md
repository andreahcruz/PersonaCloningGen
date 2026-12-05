# Mixed-format raw-text style adaptation

Question: does one raw-text pass on authentic blogs plus suitable LinkedIn and X posts improve author-style fidelity over the blog-only raw-text adapter and over checkpoint 250?

Checkpoint 250 stays. SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. This run did not load it, resume it, or merge anything into it.

## Preceding StyleAdaptedLM result

`experiments/EXP-20261116-001-raw-text-style-transfer` is the prerequisite and was left unchanged.

The local non-instruct base was available: `meta-llama/Llama-3.1-8B`, revision `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`. Its snapshot has weights and no tokenizer files. The shared Llama 3.1 vocabulary was copied from the already-local instruct tokenizer. No model was downloaded. Static and load preflight both passed. The base is a real base model: sampled weights differ from the instruct tensors, and the architecture matches (32 layers, hidden 4096, seven LoRA targets).

The blog-only adapter `0c441f6933b65a7397e0877c31513872ba389cb0854cd70eaf4803a8c9ec846f` was trained on 1,637 admitted train blog bodies, 2,094,318 sequence tokens, end-of-text token 128001, one fresh pass of 103 steps. Transfer onto `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` revision `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec` passed: all 224 B matrices nonzero, chat template intact, instruct weights and checkpoint 250 unchanged, adapter application reversible. Logit movement when the adapter was disabled was 3.375.

October 2026, retrieval off, said that transfer was operational and the style result was negative. Style distance versus checkpoint 250 was +0.368, interval [+0.318, +0.416], on blogs, LinkedIn, and X. The first-100-word diagnostic was +0.476, interval [+0.367, +0.596]. Task adherence was +0.027, interval [+0.012, +0.042]. Copy failures were zero. Versus the unmodified instruct model, pooled style distance included zero. That negative result is why this follow-up was allowed to ask a different mixture question. It did not show that raw-text adaptation cannot work.

## Frozen mixture

The plan in `config/training_plan.json` was written before the first optimizer step and was not revised. Dataset SHA-256 `28ee744a733efad48813792c0217ba43f64973571ba394b5eaeac14f1bde90b9`.

| Source | Documents / visits | Supervised tokens | Share of supervised tokens |
| --- | ---: | ---: | ---: |
| Blog, complete articles | 1,637 | 2,092,681 | 91.7% |
| LinkedIn | 427 | 104,039 | 4.56% |
| X | 1,210 | 85,289 | 3.74% |
| Total | 3,274 | 2,282,009 | 100% |

Sequence tokens: 2,285,283. Longest document: 13,433. None exceeded 16,384. Expected optimizer steps: 205, with a final remainder of 10 documents.

Sampling policy: one visit to every blog from the blog-only run, so blogs are half of the optimizer steps. Social visits are capped at the same 1,637. Every style-eligible LinkedIn post is kept (395 arguments, 4 questions, 28 anecdotes). The remaining 1,210 X slots take every X anecdote (57) and every X question (254), then split the rest with seed 42 into 450 arguments and 449 short observations. There were 6,148 short observations available; 449 were kept, so short posts do not own the step count. Rejected before sampling: 732 link pointers, 434 ambiguous, 121 promotions, 81 event schedules, 25 job ads. No document is repeated. Trainer shuffle seed 42. One epoch.

Blog sequences are the blog-only sequences, including `<|begin_of_text|>` and `<|end_of_text|>` 128001. The instruct end-of-turn token 128009 is not the document delimiter. No generated topic and no `[[source]]` tag was added.

## Training

Same recipe as the blog-only run: NF4 double-quant, BF16 compute, rank 16, alpha 32, dropout 0, seven modules, 41,943,040 trainable parameters, AdamW 8-bit, learning rate 1e-4, cosine, warmup ratio 0.03, grad norm 0.3, seed 42, batch 1, accumulation 16, packing off, cuDNN SDPA, fused-loss chunk target 1.5 GB, VRAM fraction 0.93. Fresh initialization on the non-instruct base mount. Checkpoint 250 was not resumed.

The pass is three segments of one planned run. Microbatch tokens sum to 2,285,283, which is the full sequence-token count, so the resumes did not repeat a window.

| Segment | Steps | Microbatch tokens | Seconds | Minimum available RAM | GPU peak allocated | Stop |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Start | 1–48 | 563,090 | 806 | 715,005,952 | 9,517,854,208 | Single reading under a 768 MiB floor |
| Resume `checkpoint-48` | 49–196 | 1,626,708 | 2,187 | 473,358,336 | 9,839,103,488 | Three readings under a 512 MiB floor |
| Resume `checkpoint-196` | 197–205 | 95,485 | 682 | 107,532,288 | 8,853,683,712 | Completed |

Final adapter SHA-256 `e00835515d8e56a3a79c78e7e1a930d7936bac80028178f2c11b208e0fabd1ad`, saved at `adapter/final`. The trainer field `train_loss: 0.0928` is the last segment's logged losses divided by global step 205. The nine logged step losses in that segment are 1.92 to 2.22. The 0.0928 figure is not the mean loss of the pass.

Host RAM fell to 102.5 MiB on the step-200 log, below the historical 200 MiB danger line. The guard required three consecutive readings under 256 MiB, so that single dip did not stop the process. The next readings recovered, and the process exited after step 205 with a verified adapter hash. GPU free was reported as 0 bytes on steps 201 and 202 while peak allocated stayed at 8.45 GiB; there was no CUDA out-of-memory error.

## Transfer

`metrics/transfer.json` is PASS. The LoRA file was copied and its base path was pointed at the pinned NF4 instruct snapshot. Tensor bytes were unchanged. All seven modules have 64 tensors. All 224 B matrices are nonzero. Disabling the adapter moves next-token logits by a max absolute difference of 5.0. The chat template contains the instruct header. The instruct `model.safetensors` hash and checkpoint 250 were unchanged. The adapter is applied at inference. It is not written into the base weights and it is not combined with checkpoint 250.

## Scores

October 2026 evaluator, `october-2026.v1`, writing calibrated because `writing_order_holds`, judge `qwen2.5:14b`, retrieval off. The 30-topic gold file is unchanged. The mixed arm was generated new: 120 cells, one-line prompts, budgets 768/320/160/768, seeds `42 + topic_index*4 + medium_index`. The unmodified instruct arm and the blog-only arm are the EXP-001 generations. Checkpoint 250 is arm B of `experiments/EXP-20261114-004-architecture-panel`. Copy failures are zero on all four arms. Format pass did not differ on any format.

Lower style and perspective distances are closer to the author. A positive difference means the mixed adapter is farther than the named comparison. Intervals are 95 percent paired bootstrap intervals.

| Comparison | Mean difference | Interval |
| --- | ---: | --- |
| Style vs checkpoint 250, blogs + LinkedIn + X | +0.502 | [+0.446, +0.554] |
| Blog style vs checkpoint 250 | +1.230 | [+1.113, +1.349] |
| LinkedIn style vs checkpoint 250 | +0.338 | [+0.286, +0.389] |
| X style vs checkpoint 250 | −0.061 | [−0.110, −0.017] |
| Perspective vs checkpoint 250, same three formats | +0.374 | [+0.255, +0.491] |
| Fixed-length style, first 100 words, vs checkpoint 250 | +0.484 | [+0.393, +0.579] |
| Style vs blog-only raw text | +0.134 | [+0.076, +0.194] |
| Fixed-length style vs blog-only | +0.009 | [−0.093, +0.108] |
| Style vs unmodified instruct | +0.111 | [+0.048, +0.176] |
| Fixed-length style vs unmodified instruct | −0.041 | [−0.140, +0.058] |
| Task adherence vs checkpoint 250, all four formats | +0.022 | [+0.006, +0.038] |
| Writing quality vs checkpoint 250 | +0.547 | [+0.458, +0.640] |
| Completion vs checkpoint 250 | +0.425 | [+0.350, +0.492] |
| Word count vs checkpoint 250 | −25.5 | [−39.2, −8.9] |

X is the only format whose style distance moved closer to checkpoint 250, and its interval excludes zero. Perspective on X still moved farther (+0.149, interval [+0.049, +0.239]). Blogs carry almost all of the pooled style loss. The first-100-word diagnostic agrees with the full-text comparison against checkpoint 250, so the blog gap is not only a length effect. Blogs are shorter than checkpoint 250 by about 56 words. Against the blog-only adapter, length is effectively unchanged and the fixed-length interval includes zero, while the full-text style interval still says the mixed adapter is farther.

Task adherence is slightly higher than checkpoint 250. Writing quality and completion are higher. Format compliance and copying hold. Instruction following did not collapse. Those guardrails do not offset the style and perspective movement.

The fixed-length comparison with checkpoint 250 has 59 rows. The other fixed-length comparisons have 60. One checkpoint-250 blog or LinkedIn cell had no fixed-length distance.

## What this comparison can support

The four scored systems use different objectives and different token mixtures. Checkpoint 250 is topic-to-document SFT. The two raw-text adapters share a base, a loss, a LoRA configuration, and a transfer method, and they differ in mixture and step count (103 versus 205). Social text is 8.3 percent of supervised tokens and half of the visits. A style gap between the mixed adapter and the blog-only adapter is a property of this whole mixture, not a clean estimate of the effect of adding one social post.

The 30-topic file remains the reused comparison benchmark. TASK-002 found gold-family exposure in training. These intervals are benchmark comparisons.

## Directions

A. Checkpoint 250 is the closest of the four scored systems on style and perspective. It stays selected.

B. Blog-only raw text is farther from the author than checkpoint 250 on style, including at a fixed length, with instruction following intact.

C. Mixed-format raw text is farther than checkpoint 250 and farther than the blog-only adapter on pooled style. The X-only style movement toward checkpoint 250 does not carry the pooled result, and perspective on X moved the other way.

D. A future topic-conditioned SFT can reuse the 205 inventoried social candidates, with the noise disclosed below. That continues the only objective that has been closer on this benchmark. It has not been run, so it is a proposal rather than a result.

E. Preference optimization waits. EXP-20261115-008 judged 24 authentic-versus-checkpoint-250 blog pairs and produced 1 suitable, 14 questionable, and 9 unsuitable. Those rows are not usable DPO preferences.

The next experiment most likely to improve authentic author fidelity is D: one new topic-conditioned SFT that keeps authentic targets, uses the inventoried candidates, and is scored against checkpoint 250 before anything replaces it. Another raw-text mixture and a DPO run are weaker bets on the evidence in hand. The design is `TOPIC_SFT_DESIGN.md`. It is not authorized by this run.

## Social topic inventory

No new labels were generated. Tiers are in `metrics/label_inventory.json`. Priority on a document that appears in more than one source is: known invalid, audited suitable, automatic accept with the original topic, automatic accept after an unaudited rewrite, then rejected or uncertain.

| Tier | Documents |
| --- | ---: |
| Audited suitable | 103 |
| Automatic accept, original topic | 77 |
| Automatic accept, unaudited rewrite | 25 |
| Rejected or uncertain | 47 |
| Known invalid | 17 |

The fresh audit in EXP-20261115-005 contributes 95 suitable document ids. That is 95 of 103 audited accepts, about 92 percent. The merged suitable tier is 103 because EXP-20261115-007 known-case rows that were not bad topics are included. The 92 percent figure describes that audited sample. It does not identify which of the 102 automatic accepts are wrong, and it is not a reason to regenerate them.

Known audit failures removed from the suitable set include the event listing, the job advertisement, the quotation-plus-link, the topic that copies an instruction, the link pointer, the third-party quotation, the clip pointer, and the topic that copies a punch line. Content classes rejected from candidacy are job ads, events, link pointers, promotions, reposts or quotations, and ambiguous rows.

The candidate file has 205 rows: the suitable tier plus both automatic-accept tiers. The two automatic tiers are flagged `disclosed_noise: true`. A neutral topic stays when the author-written post addresses it. The topic does not have to state the author's conclusion. The author-written target is unchanged.
