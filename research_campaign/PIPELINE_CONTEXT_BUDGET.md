# Pipeline context budget

Measured on the RTX 5070 Ti, 16,303 MiB, during the EXP-20261130-002 drafts. Output allowance stayed 4,096 new tokens. No prompt was tokenizer-truncated. Shared GPU memory stayed 0. The 8,192-token prefill was not repeated.

## What fit

| Condition | Prompt tokens | Largest total sequence | Peak NVIDIA used | Peak allocated |
|---|---:|---:|---:|---:|
| Title only, reused | 63–74 | 3,282 | 9,407 MiB | 6,199 MiB |
| Compatibility contexts | 263–286 | 2,051 | 10,553 MiB | 5,977 MiB |
| Persona | 260–271 | 1,723 | 12,621 MiB | 5,919 MiB |
| Format spec | 169–180 | 4,276 | 12,708 MiB | 6,379 MiB |
| Dense, four hits | 376–1,316 | 5,196 | 12,620 MiB | 6,543 MiB |
| LightRAG | 1,207–2,014 | 5,776 | 12,703 MiB | 7,198 MiB |
| Combined | 1,218–2,032 | 6,039 | 12,713 MiB | 7,220 MiB |

The largest measured sequence is the combined draft for `development:06`: 1,943 prompt tokens plus 4,096 generated tokens. Device memory stayed about 3.5 GiB under the card. A 4,096-token prefill had already been shown to fit. These runs add the missing piece: a real supplementary prompt plus a full 4,096-token generation also fit, up to a total of 6,039 tokens.

## Budget that was applied

Prompt tokens were kept at or below 2,048 so the prompt plus the 4,096 output allowance stayed at or below 6,144, away from the unreliable 8,192 prefill. Whole evidence blocks were dropped when a prompt would have passed 2,048. Text inside a block was not cut.

That rule dropped the relationship block on 5 of 8 LightRAG prompts and, in the combined arm, 9 dense or graph hits and 7 relationship blocks. After those drops, the largest prompt was 2,032 tokens. The relationship text is the part that does not reliably fit beside four source passages, the persona summary, and the format spec.

## Output cap

The 4,096-token ceiling, not GPU memory, stopped three single-component drafts and four combined drafts. A length stop is not a completed article. Sentence-final punctuation on a length-capped draft is not evidence that the draft finished.

## Working limit

For this adapter and card, a conditioned prompt of about 2,000 tokens plus 4,096 new tokens is practical. The relationship block needs its own shorter budget before a combined prompt can keep every retrieved line. Do not raise the output ceiling, and do not prefill 8,192 tokens.
