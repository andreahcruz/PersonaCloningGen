# Preceding task

EXP-20261117-001 finished. Its conclusions are reused and not revised.

Checkpoint 250, hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, remains the generator. The expanded adapter `ebea03073c08af1ff691ff8f10f72da3187fa331e6b514f5727d181592ce7585` was not promoted. No generator training is part of this follow-up.

What that run established:

- A length-stop trim changed 1 of 8 saved development baselines. Style distance on that draft moved by −0.0006. The sentence-final increase is mechanical. EOS text was left unchanged.
- On development questions 005–008, blog drafts at a 2,008-token ceiling all stopped on EOS, at a mean of 620 tokens. The historical 768 ceiling cut 3 of 4 mid-sentence.
- LinkedIn at 551 tokens stopped on EOS in 3 of 4 drafts. One still stopped mid-list. One EOS draft ends on a link and fails the sentence-final gate.
- X at 91 tokens stopped on the cap in 3 of 4 drafts. X at 160 stopped on EOS in 2 of 4 and runs long relative to the corpus median of 40 tokens.
- The production preset is blog 2,008, LinkedIn 551, and X 160, with optional cleanup only after a length stop. Retrieval stays off. The command is `experiments/EXP-20261117-001-production-inference/config/infer.py`.
- Those 24 drafts are the reusable checkpoint-250 development generations. This experiment does not regenerate them unless a later reranking gate, frozen in `config/gates.json`, is actually met.

The October evaluator, both adapters, and the earlier experiment outputs were not modified.
