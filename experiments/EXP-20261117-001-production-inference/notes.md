# Production inference for checkpoint 250

Question: can checkpoint 250 produce complete blog, LinkedIn, and single X drafts from the unchanged one-line prompt if the generation ceiling is raised and an unfinished tail is removed?

Held fixed: adapter `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`, temperature 0.7, top_p 0.9, repetition penalty 1.15, retrieval off, and the October evaluator ceilings. No training. Development questions 005–008 only. Questions 001–004 and the frozen 30-topic panel were not regenerated.

The sentence trim reads the eight saved baseline drafts in EXP-20261116-004 and does not write back. Six were already EOS and were left unchanged. One length-capped draft was already sentence-final. One unfinished tail was removed. Sentence-final rate moved from 0.75 to 0.875. Style distance on that one trim moved by −0.0006. Mean length moved from 313.5 to 312.25 words. The sentence-final gain is the mechanical result of deleting the tail.

The budget pilot is 24 new generations: four questions, three formats, two ceilings. Blog at 2,008 tokens stopped on EOS in all four drafts (mean 620 tokens). Blog at 768 stopped on the cap in three of four. LinkedIn at 551 stopped on EOS in three of four; one draft still died mid-list. LinkedIn at 320 stopped on the cap in two of four. X at 91 stopped on the cap in three of four. X at 160 stopped on EOS in two of four. Eight-gram repetition was 0 in every cell. Style distance on the naturally finished blogs was higher than on the capped 768-token blogs (0.678 versus 0.567). That comparison is this development slice only.

Production ceilings are blog 2,008, LinkedIn 551, and X 160. The 91-token X ceiling is not used. Optional cleanup applies only after a length stop, and the original text stays in the log.

Failure: specific numbers, dollar amounts, and URLs in these drafts were not checked against a source. A draft that ends on a link can be a natural EOS and still fail the sentence-final gate. X is not a finished format.
