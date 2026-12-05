# Generation and termination audit

The historical full-article contract and the new closeout loader use the same termination behavior. No EOS token was suppressed, and no minimum output length was added.

## Effective settings

The locked generation call sets `do_sample=True`, temperature 0.7, top-p 0.9, and repetition penalty 1.15. It sets `max_new_tokens` and does not set `min_new_tokens`, `min_length`, `top_k`, `num_beams`, `no_repeat_ngram_size`, `forced_eos_token_id`, or stop strings.

Inherited model defaults, read from the pinned snapshot and from the loaded pass-2 process:

| Setting | Effective value | Source |
|---|---|---|
| `max_position_embeddings` | 131072 | base `config.json` |
| `generation_config.max_length` | 131072 | base `generation_config.json` |
| `tokenizer.model_max_length` | 131072 | loaded tokenizer |
| `do_sample` default | true | generation config, also set explicitly |
| temperature default | 0.6 | generation config; the call overrides it to 0.7 |
| top-p default | 0.9 | generation config; the call sets the same value |
| EOS ids | 128001, 128008, 128009 | generation config |
| tokenizer EOS | 128009 | `<\|eot_id\|>` |
| pad id in the call | 128009 | historical calls set pad to the tokenizer EOS, not config pad 128004 |

When both `max_new_tokens` and `max_length` are present, transformers uses `max_new_tokens`. The 131072 `max_length` does not become the output budget. The closeout run printed that warning on the first capacity call.

The chat template is one user message plus the generation prompt. The closeout tokenizer call sets `truncation=False`. The historical independent generator did not pass `truncation=True` either. No wrapper in the locked path silently cuts the prompt. The separate pipeline in `host_finetune/checkpoint250_pipeline.py` refuses a prompt that does not leave room for the output budget inside its 4,096 window. It does not truncate.

KV cache is the transformers cache created inside `generate`. The closeout process does not import Unsloth, so Unsloth fast inference is not enabled on this path. `torch.inference_mode` wraps the call.

## Legitimate stops

A natural stop is a final token in {128001, 128008, 128009}. The historical scorer labeled `end_of_turn` only when the last token was 128009 and the draft was shorter than the cap. Across the 128 stored multitask pass-2 independent drafts, every stop was either `end_of_turn` or `token_cap`. None was `other`, so no draft in that file stopped on 128001 or 128008 without being labeled. A token-cap stop is forced by the budget. It is not a natural end-of-turn.

## Stored independent drafts

These 128 drafts are the consumed multitask pass-2 arm. They were not regenerated.

| Quantity | Value |
|---|---|
| Tokens | min 280, median 2003, p90 2008, max 2008 |
| Words | min 222, median 1364, p90 1517, max 1594 |
| Natural end of turn | 65 |
| Token cap | 63 |
| High-confidence incomplete | 23 |
| Incomplete and token-capped | 18 |
| Incomplete and natural end of turn | 5 |
| Citation artifact | 34 / 128, mean 0.2656 |
| Full-article style | 0.5661 |
| First 200 words | 0.7054 |
| First 400 words | 0.5737 |

The 23 incomplete endings are mostly forced caps: 18 of 23. The five natural incomplete endings are one dangling function word, three dangling punctuation marks, and one unclosed quote. The capped incomplete endings are nine dangling function words, three unclosed quotes, three dangling punctuation marks, and three dangling dashes. An unflagged draft is not a proven complete article. Sixty-six drafts are in the abstain class.

Length and style move only slightly. Natural endings average 880 words and style 0.5612. Capped drafts average 1,451 words and style 0.5712. First-200 style is 0.7090 on natural endings and 0.7017 on capped drafts. The longer capped drafts are not closer to the author on the full article. The median sits at the cap because 63 drafts are censored at 2,008 tokens, so this distribution does not show how long those drafts would have run.

## Adopted change

None. The closeout call passes the generation-config EOS list explicitly. That is the list `generate` already used when `eos_token_id` was omitted. Pad remains the tokenizer EOS, matching the historical calls. No minimum length and no EOS suppression were added.
