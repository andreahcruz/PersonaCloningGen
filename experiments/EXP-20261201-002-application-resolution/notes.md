# Notes

Question: can prompting and compact context fix topic-conditioned social posts and the use of supplied figures, or does each gap need its own supervised proposal?

Held fixed: pass 2 and its weights, closeout tokenization, temperature 0.7, top-p 0.9, repetition penalty 1.15, natural EOS, and the 4,096-token total policy. The 64-title panel and the 376 reserved families were not read.

What ran: a 3,072-token prefill and a 1,536-token forced decode, retrieval for five new development titles, and 70 generations. Four of those generations are invalid confirmation rows from a prompt-routing bug. The corrected four X drafts were generated afterward.

Result: compact retrieval fits in the prompt. Supplied figures were not used. X length guidance stopped the old panel and missed the fresh titles. Mixed SFT is proposed and was not run.
