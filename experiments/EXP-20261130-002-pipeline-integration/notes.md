# Notes

Question: can supplementary context improve personalized generation on multitask DPO pass 2 without replacing the learned style, and which existing component is technically usable?

Held fixed: the pass-2 adapter, transformers 4-bit NF4 plus PEFT, temperature 0.7, top-p 0.9, repetition penalty 1.15, 4,096 new tokens, batch size 1, and EOS ids 128001, 128008, and 128009. The original instruction stayed verbatim. No weights were trained. The consumed 64-title panel and the 376 reserved families were not read. The Qwen judge was not used.

The four compatibility titles are the closeout smoke titles. The eight pilot titles were fixed before generation from the diagnostic subset: four conventional and four Dear SaaStr. Title-only drafts were reused from the closeout panel when the instruction, seed, ceiling, and adapter matched.

Retrieval used `lemkin_train_only` at 21,193 documents and a copy of the LightRAG snapshot. The snapshot directory was not the query workdir. Target group ids were excluded. The catalog has no populated duplicate-family field, so no additional family ids were available. All kept hits were train-split.

Failures and limits: the appended excerpt continues an unfinished sentence. Sentence notes missed the topic floor. Relationship blocks and some combined hits were dropped to keep prompts at or below 2,048 tokens. Seven drafts hit the 4,096 output cap. One dense draft shared 10 words with a passage. No GPU run spilled into shared memory. The duplicate begin-of-text token from the closeout tokenizer call was preserved and does not explain the excerpt-only failure.

Fifty-two new drafts and eight reused drafts were scored. System placement is recorded in DEC-036 for later tests. It does not replace the standalone one-user-turn call.
