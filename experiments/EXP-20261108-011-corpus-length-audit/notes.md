# Full-document length audit

Question: what is the shortest Llama 3.1 sequence length that keeps most eligible blog, LinkedIn, and X documents whole, and how much do YouTube transcripts change the token workload?

CPU tokenization only. No GPU, no training, no edits to source or training files. The active instruction-v2 run was not stopped.

## Method

Tokenizer: `host_finetune/output/lemkin_lora_relabel`, `tokenizer.json` SHA-256 `6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b`, the pin in `experiments/EXP-20261108-006-instruction-readiness/config/pins.json`. Revision named there is `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`. `model_max_length` was raised so nothing was truncated. The longest chat string measured 23,114 tokens.

Eligible document: a cleaned row at or above the builder word floor in `host_finetune/build_sft_from_cleaned_sources.py` (50 words; X is 12). Instruction text is `instruction_for` plus `_title`. The fit length is `training_text_from_row`: user instruction, full document as the assistant, Llama chat template, special tokens included, `add_special_tokens=False` on that rendered string. Body tokens are the document alone.

Code: `config/measure_lengths.py`. Tables: `metrics/lengths.json`.

## Provenance

Raw files in `data/` still hold the scraped rows, including empty transcripts. `data/cleaned/` is the footer, promo, and LinkedIn-chrome filter. The 1,600-character builder file `host_finetune/data/dataset_from_cleaned_sources.jsonl` still reconstructs every eligible cleaned document at 98% whitespace-normalized coverage or better.

`select_balanced_rows` drops every SaaStr YouTube chunk and caps X near the blog row count. The relabel file then drops unfinished transcript slices, leaving 44 `youtube_jason` rows out of 26,545. The trainer running now reads `experiments/EXP-20261108-007-instruction-pair-v2/raw/control.jsonl` and then the independent twin: 10,965 blog slices, 2,702,574 supervised body tokens, no YouTube.

## Limits

Transcripts have no speaker labels, so guest speech inside the Jason channel cannot be separated. Forty-eight eligible LinkedIn posts (12,464 body tokens) name an author other than Jason M. Lemkin. Blog rows have no byline. Chat-minus-body overhead has median 77 tokens; LinkedIn and X titles repeat the opening of the target. VRAM was not measured. Full-document fit is not a claim that 1,024, 2,048, or 4,096 training fits in 16 GB.
