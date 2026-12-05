# Extractor comparison

The frozen sample and the earlier outputs stay in place. This pass does not call Llama, PEGASUS, or TinyStyler.

## Approaches that are available

| Approach | What is on this machine | Decision |
|---|---|---|
| Llama 3.1 8B Instruct rewrites | Already failed three JSON runs and one sentence-rewrite run | Not repeated |
| PEGASUS paraphrase | Failed the TinyStyler pair reading | Not repeated |
| Qwen2.5 7B and 14B | Cache directories have no weight files | Not a usable model |
| Llama 3.2 3B Instruct | Tokenizer only | Not a usable model |
| Paid extraction API | No authorized credential | Not called |
| Span-copying claim pipeline | Deterministic code, no generation | Run on the same eight documents |

No stronger instruction model is installed. Downloading one was not started, because the C: drive was recently filled by model weights and a new download would be a different project decision.

## What the new pipeline does

It splits the first 700 words into sentences and keeps the sentence as the claim. A question stays a question. A quotation stays inside quotation marks. Negation, hedges (`might`, `maybe`, `perhaps`, `I think`, `I believe`, `seems`, `could`), and causal markers (`because`, `therefore`, `caused`, `led to`) must still appear in the output. The only edits are dropping a leading `So`, `OK`, `Okay`, `And`, `Well`, or `Now`, and replacing a leading `I think` or `I believe` with `The writer thinks` or `The writer believes`. Nothing else is rewritten.

This is not the paper's GPT-4o mini rewrite. It is a test of whether source spans can be made style-neutral without a generative extractor.
