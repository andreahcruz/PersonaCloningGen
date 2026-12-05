# Handoff

Checkpoint 250 stays: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No training run. EXP-20261116-003 and EXP-20261116-004 were not modified. The October evaluator was not run.

Sentence trim on the eight saved development baselines changed one draft. Style distance on that draft moved by −0.0006. The sentence-final increase is mechanical.

The 24-draft development pilot, questions 005–008:

- Blog 2,008: 4/4 EOS, mean 620 tokens, style distance 0.678. Blog 768: 1/4 EOS, style distance 0.567.
- LinkedIn 551: 3/4 EOS, mean 331 tokens. One draft still stops mid-list. One EOS draft ends on a link and fails the sentence gate.
- X 91: 1/4 EOS. X 160: 2/4 EOS, and those posts are long for the corpus.

Production command: `config/infer.py`, preset `production` (blog 2,008, LinkedIn 551, X 160), cleanup only after a length stop, original text logged. Retrieval stays off. See `RAG_RECOMMENDATION.md`.

Ready for a blog and LinkedIn style demo if the UI says the draft is generated and not source-checked. Not ready for single X posts. Not ready for any use that treats numbers, anecdotes, or URLs as verified.
