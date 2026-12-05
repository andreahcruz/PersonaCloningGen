# Full-document protocol

Experiment `EXP-20261126-007-dpo-full-document`. Checkpoint 250 stays the selected adapter. Nothing in this run is promoted.

## Arms

Both arms use the original 12 preference triples in `experiments/EXP-20261124-001-authentic-dpo/raw/pairs_base.jsonl`, in the stored order: `blog:3`, `blog:236`, `blog:460`, `blog:679`, `blog:929`, `blog:1198`, `blog:1565`, `blog:1842`, `blog:2189`, `blog:2527`, `blog:2850`, `blog:3146`. Rejected strings were not regenerated. Sequences were encoded from the stored strings with the pinned Llama 3.1 tokenizer. Title instructions, prompt masking, and stop-token handling are the training code's existing rules: the user-turn end-of-turn token stays in the prompt and is masked; a completion end-of-turn token is supervised only when the completion fits; a truncated completion does not receive an extra stop token.

| Arm | Ceiling | Loss chunks | What fits |
| --- | ---: | ---: | --- |
| `short_896` | 896 | 1,024, so an 896-token sequence is one chunk | Four chosen articles are cut. Eight chosen articles and all 12 rejected responses fit, including their stored end-of-turn tokens. |
| `full_5137` | 5,137 | forced 1,024-token chunks | All 12 chosen articles fit, including `blog:236` at 5,137 tokens and its natural end-of-turn token. No pair is padded to the ceiling. |

Short-arm chosen completion counts match the seed-299 step-0 replay panel. The full arm raises if any chosen sequence is truncated or does not end with the end-of-turn token. That check passed.

## Recipe held fixed

- Initial policy and frozen reference: checkpoint 250, adapter left on, safetensors `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.
- Beta 0.1. Constant AdamW learning rate 5e-6. Library defaults for weight decay, betas, and epsilon. Gradient clip 1.0. No scheduler.
- 24 optimizer steps. One pair per step, `step % 12`, so each pair is seen twice. Effective batch 1.
- Original LoRA configuration from checkpoint 250. Dropout 0.
- Sequence-summed DPO, not a token average. The optimized path evaluates both sequences, forms the margin, and runs two weighted backwards. At a zero margin those weights are −0.05 and +0.05 and the loss is `log(2)`.
- Reference log probabilities were recomputed for each arm with the same chunked cuDNN path, then frozen. The short arm was also compared with the archived eager cache and was not required to match it. That cache used default SDPA. The largest absolute gap is 2.399 nats, on `blog:929` rejected. Policy and reference inside each new arm both use cuDNN, so step 0 of each arm has margin 0.
- Checkpoints and optimizer states at steps 6, 12, 18, and 24.

## What was not changed

Checkpoint 250, the original 12-pair adapter, both replay seeds, the dataset-sensitivity adapters, and the content-matched adapters were hashed before the follow-up and matched their identity files. Checkpoint 250's hash was checked again after each arm. The confirmation panel and `data/openai_ft/lemkin_gold_eval.jsonl` were not read. No beta sweep, learning-rate sweep, larger preference file, retrieval run, or completion-only preference set was trained.

## Evaluation contract

Development titles only, 24 rows, condition `p0`, from the frozen topic file. Controls copied from existing generations where a full panel exists. The archived replay step 12 contains only `development:00` through `development:07`, because that experiment generated intermediate checkpoints on an eight-title subset and step 24 on all 24. The missing 16 step-12 drafts are generated from the frozen seed-299 step-12 adapter under this same contract and marked `filled_missing_historical_rows`. The adapter file is not rewritten.

Generation settings: the stored one-line instruction, chat template, temperature 0.7, top-p 0.9, repetition penalty 1.15, 2,008 new tokens, the topic seed, retrieval off. Scoring reuses the October style distance, fixed-length style at 200 and 400 words, perspective features, topic coverage, repetition, source 8-gram overlap, citation-artifact flags, and sentence-final completion. Paired intervals use seed 298. The development panel is exploratory.
