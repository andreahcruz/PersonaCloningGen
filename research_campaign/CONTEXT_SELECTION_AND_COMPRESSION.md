# Context selection, compression, and capacity

## Capacity, kept separate from the policy

EXP-20261201-001 demonstrated a 4,096-token prefill plus 64 sampled tokens at about 15 tokens per second. It also showed that a 6,144-token prefill was too slow and reserved memory above the card. The 4,096-token total-sequence rule was a conservative policy so a long prompt and a long completion would not be stacked into that bad region. It was not itself a demonstration that generation stops working at 4,096 total tokens.

A clean follow-up on this machine, recorded in `experiments/EXP-20261201-002-application-resolution/metrics/boundary.json`, separated the two sides. A 3,072-token prefill took 1.977 seconds and nvidia-smi reported 10,860 MiB with no shared memory. A 48-token prompt then produced 1,536 forced tokens, with EOS suppressed, in 84.4 seconds at 10,987 MiB. That output probe is hardware only. It shows a long completion from a short prompt can finish well inside the card. It does not show a 4,096-token completion, and the earlier forced run that stopped at 3,328 tokens had followed the rejected 6,144 prefill, so that stop stays confounded.

The operating policy remains a 4,096-token total. The demonstrated fast prefill is 4,096 tokens, and 3,072 is also fast. Tokenization, temperature 0.7, top-p 0.9, repetition penalty 1.15, and the EOS list were not changed.

## Compact assembly

The assembler ranks slots and records every inclusion. User-supplied text is required and is not dropped. After that, in drop order from the end, the slots are a one-line empirical format note, one same-medium style example trimmed to 35 words, a persona line only when a stored framing phrase overlaps the title, up to four LightRAG lines, and up to two dense excerpts trimmed to 40 words. An 8-word opening that already appeared in an earlier slot is removed. The rendered prompt must fit 768 tokens for a blog and 1,536 for LinkedIn. Provenance is the excerpt id, the LightRAG query copy, or `persona_profile`.

On all ten compact generations the kept slots were dense, LightRAG, style, and format. Persona was omitted because the title did not overlap the stored framing list. Nothing was dropped for budget. Prompt length was 351 to 415 tokens. The previous full blog stack had dropped factual excerpts and LightRAG at a 562-token prompt. This run did keep the retrieval slots, because each one was shortened before packing. That is the test the earlier stack did not give.

## Comparison

On the three new conventional titles, fine-tuning-only blogs ended on EOS with style distance 0.563 and topic coverage 0.871. Compact blogs on the wider six-title pool, which includes the old panel, had style 0.544 and topic 0.868, with 4 of 6 ending on EOS. The proxies are close. The qualitative audit of the earlier full stack still applies to long concatenated context: lists, promotions, and one 8-word overlap. Compact context fits. It does not earn a default place on an ordinary blog.

LinkedIn compact on six titles had style 0.455 and topic 0.908, against fine-tuning-only style 0.593 and topic 0.824 on the three new titles. Those sets are not the same titles, so the gain is provisional. On the two confirmation titles the compact LinkedIn drafts both hit 768 tokens and were incomplete, while fine-tuning-only ended once. Compact retrieval is available when a request asks for grounding. It is not the default, and the controlled-fact test shows that fitting a slot into the prompt is not the same as the model using it.
