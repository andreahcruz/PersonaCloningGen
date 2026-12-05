# Notes

Question: on the four saved production topics, how does the pinned base model differ from checkpoint 250 when the prompt, seed, and decoding match?

Held fixed: checkpoint-250 texts, the 2,008 cap, temperature 0.7, top-p 0.9, repetition penalty 1.15, and the October distance functions. No adapter was loaded for the base run. The frozen test was not read.

Base drafts stopped on EOS at 507, 572, 569, and 500 tokens. Style distance was lower for checkpoint 250 on all four. Coherence was not.
