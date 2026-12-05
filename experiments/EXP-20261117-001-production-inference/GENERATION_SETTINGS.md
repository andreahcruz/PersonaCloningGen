# Format settings

The command is `config/infer.py`. It loads the checkpoint 250 directory with Unsloth in 4-bit and refuses to run if the adapter file hash changes or if `peft_config` is missing. It does not call Ollama.

Prompt contract, unchanged:

- Blog: `Write a blog post in the style of Jason Lemkin about: {topic}`
- LinkedIn: `Write a LinkedIn post in the style of Jason Lemkin about: {topic}`
- X: `Write an X post in the style of Jason Lemkin about: {topic}`

The requested format is the format that is generated. Optional context is appended only when the caller passes it. Context is not treated as verification.

Decoding matches the historical generator: temperature 0.7, top_p 0.9, repetition penalty 1.15. The local window is 4,096 so a 2,008-token budget fits. `host_finetune/compare_adapters.py` still refuses a budget that would pass 2,048, and that file was not changed. October panel ceilings remain 768, 320, and 160.

| Preset | Blog | LinkedIn | X | Role |
| --- | ---: | ---: | ---: | --- |
| october | 768 | 320 | 160 | Historical comparison ceilings |
| corpus_p90 | 2,008 | 551 | 91 | Corpus ceilings, including the X ceiling that truncated |
| production | 2,008 | 551 | 160 | Default. Blog and LinkedIn from the corpus arm; X kept at 160 |

Cleanup default is on. It changes the returned text only when the stop was the token cap, the cut keeps at least half the draft, and a sentence boundary was found. `original_answer` and the cleanup record are appended to `raw/inference_log.jsonl`.

These maxima are not target lengths. On this development slice the model stopped blog drafts at a mean of 620 tokens and LinkedIn drafts at a mean of 331 tokens.
