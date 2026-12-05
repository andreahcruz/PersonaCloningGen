# What the production-inference task finished

`experiments/EXP-20261117-001-production-inference` completed. Its reports, `raw/budget_pilot.jsonl`, and `config/infer.py` are the record. This note does not rerun them. Checkpoint 250 remains `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

| Item | Status |
| --- | --- |
| Production-length generation | Done. 24 checkpoint-250 drafts, development questions 005–008, retrieval off. Blog and LinkedIn at the corpus ceilings, and the same prompts at the October ceilings. |
| Length analysis | Done. Blog at 2,008 tokens: 4/4 EOS, mean 620 tokens. LinkedIn at 551: 3/4 EOS, mean 331 tokens. X at 91: 1/4 EOS. X at 160: 2/4 EOS, mean 129 tokens. |
| Sentence-boundary trim | Done. One of eight saved development baselines changed. Style distance on that draft moved by −0.0006. The sentence-final bump is the gate seeing a shorter string. |
| EOS and token-cap diagnostics | Done. They are the stop reasons in the table above. |
| Inference implementation | Done as a command, `config/infer.py`, preset `production` (blog 2,008, LinkedIn 551, X 160), adapter hash checked, original text logged. The application was not switched to that command. |

The October 2026 evaluator was not modified and was not rerun. The development numbers are not a replacement for that benchmark.

Neutral-rewrite contrastive work in EXP-20261117-002 and EXP-20261117-003 ended without a usable preference set. No discriminator and no DPO run.
