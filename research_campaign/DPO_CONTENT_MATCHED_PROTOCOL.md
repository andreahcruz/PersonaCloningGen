# Content-matched DPO protocol

Written before any paraphrase is generated and before the new optimizer run. Checkpoint 250 stays selected. No adapter is promoted.

## Preserved evidence

Checkpoint 250, the original 12-pair adapter, the deterministic replay, datasets A and B, and their checkpoints stay in place. The confirmation panel and the 32-topic test stay closed. Development titles are exploratory only.

The preference sources remain the original 12 triples from `EXP-20261124-001`, in that order: `blog:3`, `blog:236`, `blog:460`, `blog:679`, `blog:929`, `blog:1198`, `blog:1565`, `blog:1842`, `blog:2189`, `blog:2527`, `blog:2850`, `blog:3146`. The authentic chosen strings stay byte-for-byte. The original base-model rejections stay in that experiment for comparison and are not the new training target.

## Supervised span

The paraphrase source is the completion the original loop supervises. The chat prompt is kept. The completion, including the end-of-sequence token, is cut so prompt plus completion is at most 896 tokens. The text shown to the paraphraser is that completion with the end-of-sequence token removed. The chosen article string is not edited. A pack of that string must reproduce the same completion token ids.

## Paraphrase, frozen

Model: the pinned local Llama 3.1 8B Instruct snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`, with no adapter. Checkpoint 250 is not the writer. Decoding is greedy. New tokens are capped at the supervised completion length, excluding the end-of-sequence token. Repetition penalty is 1.0. There is no October-metric selection.

The instruction is fixed:

Rewrite the excerpt in neutral, conventional business prose. Preserve the main arguments, the author's position, and the substantive examples and claims. Reduce informal rhetoric, sentence fragments, emphasis, repetition, and conversational phrasing. Do not add arguments or examples that are not in the excerpt. Return only the rewritten excerpt.

One replacement is allowed. If the draft is empty, has fewer than 40 words, contains no letters, or echoes the instruction, the same excerpt is sent once more with the added line "Return only the rewritten excerpt." The second draft is kept even if it still fails. A failed pair is reported and is not dropped. No third draft is generated.

No separate semantic encoder is cached in this environment. Content match is content-word overlap, digit overlap, and the October distances measured after the text is frozen. The cached Style-Embedding model is a style encoder and is not used as a semantic score.

## Training and evaluation

One run uses the original recipe: checkpoint 250 as policy and reference, beta 0.1, constant 5e-6, length 896, batch 1, AdamW with the library default weight decay, LoRA dropout 0, completion-only masking, clip 1.0, and 24 steps in the original pair order. No training seed is set. Reference log probabilities are recomputed for the new rejected strings. Checkpoints are saved at steps 6, 12, 18, and 24.

Steps 12 and 24 are generated on the 24 development titles. Checkpoint 250, the original adapter, and replay steps 12 and 24 are reused only when the instruction, topic seed, and decoding match. October scoring is unchanged. Decoding settings are not edited to chase sentence-final completion.
