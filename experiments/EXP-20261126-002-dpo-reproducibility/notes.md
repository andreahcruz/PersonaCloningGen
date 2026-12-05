# EXP-20261126-002

Question: do two new training seeds, and the intermediate states of those 24-step runs, change the original 12-pair DPO result on the development panel?

Held fixed: the 12 base-rejection triples, checkpoint 250 as the initial policy and frozen reference, beta 0.1, constant learning rate 5e-6, length 896, AdamW, LoRA, and the 24-step budget. The confirmation panel and the 32-topic test are not used.

The predeclared seeds are 299 and 301. Dropout is 0 and the pair order is fixed, so a matching adapter hash means the seed did not create an independent stochastic replication.

Archived as one deterministic replay. The two seeds are not independent training replications.
