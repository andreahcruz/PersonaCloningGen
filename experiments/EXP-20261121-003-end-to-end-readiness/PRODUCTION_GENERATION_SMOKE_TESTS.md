# Production generation smoke tests

Command: `host_finetune\.venv\Scripts\python.exe -B experiments/EXP-20261121-003-end-to-end-readiness/config/production_smoke.py`

One adapter load, then eleven requests. Full records, including the generated text and token ids, are in `raw/production_generations.jsonl`. The existing `stop_metadata` and `sentence_final` functions scored the saved text. No new selector was added, and these new topics were not turned into an October style ranking.

## What loaded

Adapter `experiments/EXP-20261111-010-multitask-training/continuations/segment-006/adapter/checkpoint-250`. SHA-256 `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. Base snapshot `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec` of `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`. Decoding stayed temperature 0.7, top-p 0.9, repetition penalty 1.15.

A call to `load_adapter` with the snapshot path replaced by `C:\missing\checkpoint250-snapshot` raised, before any download: “The checkpoint-250 base-model snapshot is not on disk… The Ollama models were not substituted.”

## Budgets

The October preset was not replaced. The same RevOps prompt at seed 250 was run twice: once with the production cap of 2,008 and once with the October cap of 768. The 768 token ids are the prefix of the 2,008-token run. The October run stopped for length at 768. The production run continued and stopped for EOS at 1,208. The CLI and the demonstration default remain `october`.

Transformers warned that both `max_new_tokens` and `max_length` were set. `max_new_tokens` took precedence. The recorded caps are the requested budgets.

## Blog results

| Request | Seed | Cap | New tokens | Stop | Sentence-final | Early EOS |
|---|---:|---:|---:|---|---|---|
| Dear SaaStr, RevOps before a VP of Sales | 250 | 2008 | 1208 | eos | yes | no |
| Same request, same seed | 250 | 2008 | 1208 | eos | yes | no |
| Dear SaaStr, usage-based pricing | 251 | 2008 | 947 | eos | yes | yes |
| Procurement review versus the demo | 252 | 2008 | 1471 | eos | yes | no |
| Second product waits on renewal | 253 | 2008 | 627 | eos | no | yes |
| RevOps, October preset | 250 | 768 | 768 | length | yes | no |

The repeated seed produced the same token ids and the same text. None of the four production articles hit the 2,008 cap. Three end on a sentence under the existing checker. The second-product article stopped on EOS at 627 tokens and ends on a parenthetical note, so `sentence_final` is false. Early EOS is the existing rule “EOS before half the cap.” It is a length label, not a second quality score.

The four topics were written for this run. A search of the repository did not find those sentences in an existing file. They were not taken from the 30-topic gold file or the final blog test.

## Other requests in the same load

LinkedIn, production cap 551, seed 254: 135 tokens, EOS, not sentence-final. The prompt was the one-line LinkedIn instruction. X, cap 160, seed 255: 160 tokens, stopped for length, cut mid-sentence. Persona, format specification, and dense retrieval each generated 64 tokens so the block could be seen in a real sample. Those three are component checks. They are not quality results. Dense retrieval returned `train_16578`, `train_14881`, and `train_8256` from `lemkin_train_only`.

## Memory

Before the load, `nvidia-smi` reported 2,770 MiB used of 16,303 MiB. During generation the used figure stayed around 8.5 GiB, with a recorded high of 8,598 MiB. After unload it returned to 2,476 MiB. Free physical memory stayed near 10 GB of about 31 GB visible. The 2,008-token runs finished in 19 to 44 seconds each. The whole script exited 0 in about 232 seconds.
