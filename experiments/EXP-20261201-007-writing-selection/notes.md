Question: under a 4,096-token total sequence, is joint step 120 a stronger finished blog writer than pass 2, and can topic-conditioned X supervision be built from the existing labels?

Held fixed: pass 2 and joint steps 60, 120, and 180. Decoding 0.7 / 0.9 / 1.15. Pass 2 uses the historical double-BOS tokenization. The joint adapters use the direct chat template. The Qwen judge is not used. Reserved families are not read.

The ordinary-writing and continuation gates are in `config/gates.json`, written before these generations.

Outcome: all ten primary blogs stopped on EOS. Style means were 0.657 for pass 2 and 0.580 for step 120. DEC-043 does not promote step 120. Continuation and DPO were not run. The full context stack on step 120 repeated "No projectiles."
