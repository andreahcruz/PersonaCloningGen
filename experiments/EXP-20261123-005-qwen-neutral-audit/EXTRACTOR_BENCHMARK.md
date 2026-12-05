# Qwen extractor benchmark

The model is the local Ollama tag `qwen2.5:14b`: Qwen2, 14.8B parameters, Q4_K_M, Apache 2.0, system line "You are Qwen, created by Alibaba Cloud." No second copy was downloaded. C: had about 6.5 GB free, which is not enough for another 14B weight file.

The documents are the frozen EDITORS ids: `blog:1`, `blog:1389`, `blog:1800`, `blog:2215`, `blog:2657`, `blog:3036`, `blog:3441`, `blog:656`. Each passage is the first 700 words. Sentence candidates are chosen before any model call and written to `metrics/frozen_sentences.json`.

This is not a repeat of the Llama JSON prompt, the Llama one-sentence rewrite, or the span-copying pipeline. Those stay closed.

## Two configurations, fixed before generation

Both use temperature 0, seed 298, and at most 160 new tokens. A sentence that the checker cannot accept is not repaired by a third prompt.

### Config A — one neutral sentence or REJECT

The model sees one source sentence. It must return one line. The line is either `REJECT` or one sentence. The instruction tells it to copy numbers and units, keep the same subject, keep a question as a question, keep quoted words unchanged, and keep negation, hedges (`might`, `maybe`, `perhaps`, `could`, `seems`, `I think`, `I believe`), and causal markers (`because`, `therefore`, `caused`, `led to`). It must not use slang or an exclamation mark.

### Config B — evidence object

The model sees the same sentence and must return one JSON object with `modality`, `evidence`, and `statement`. `evidence` has to be an exact substring of the sentence. `modality` is one of `assertion`, `question`, `quotation`, `hedge`, `conditional`, or `reject`. This is a different output contract from config A, not a reworded rewrite prompt.

## Acceptance, same rules as the EDITORS audit

Automatic checks, applied after generation:

- Every digit group in the statement also occurs in the source sentence.
- A statement that names Jason Lemkin is rejected when the sentence does not.
- For `blog:1`, HappyFox quantities stay with Shalin Jain.
- A question in the source must stay a question.
- A quotation in the source must still contain the quoted words.
- Negation, hedges, and causal markers in the source must still appear.
- `folks`, `gonna`, `wanna`, and `!` fail stylistic neutrality.
- Config B also requires `evidence` to be an exact substring, and the statement's digits must be inside that evidence.

A document needs 4 to 8 statements that pass those checks. The reading then decides. If a statement's meaning cannot be established from the source sentence, the outcome is `human-verification-needed`, and that statement is not accepted. The audit does not scale unless all eight documents pass the reading.

## Result

The local model answered. Peak GPU memory on the smoke call was 12,126 MiB of 16,303 MiB. The full two-configuration run finished in about 70 seconds. No third configuration was run.

Config A, one sentence or `REJECT`, cleared the automatic checks for 5, 0, 5, 3, 2, 3, 3, and 1 statements. Only `blog:1` and `blog:1800` reached four. The audit fails.

Config B, the evidence object, cleared 5, 4, 4, 7, 1, 7, 4, and 6. `blog:2657` had only two frozen sentences and one clear statement, so it cannot reach four. The audit fails before scaling.

Reading the statements that did clear the automatic checks:

- `blog:1` turns "those 13" high-intent opportunities into "The 13 sources".
- `blog:1389` turns a heading fragment into "has generated $159 million in bookings" and drops the customers who "aren't 100% sure how".
- `blog:1800` keeps the 20%–80% range and drops word of mouth, the mini-brand, and referrals.
- `blog:2215` turns the smashed headings "My #1 Best Hack" and "#7" into a claim that the hack is point number seven.
- `blog:3036` turns "5 Interesting Learnings at $550,000,000 in ARR" into "There are 5 interesting learnings at" that revenue, and it keeps "is a smart move" as a bare judgment.
- `blog:3441` turns the link title "The Power and Honesty in a L4M Model" into a claim that the model is discussed elsewhere, and it drops the "past 8+" years from the planning sentence.
- `blog:656` turns "Throwaway Hack (60 Minutes Max)" into "a small project".

Those rows are `human-verification-needed` where the source sentence is a heading run together with the next sentence, and they are rejected where the reading can see a changed meaning. No document is accepted. The copied statements are not a training corpus.

This automated extraction branch is closed. The Llama JSON runs, the Llama sentence rewrites, the span-copying pipeline, and these two Qwen configurations are not retried.

