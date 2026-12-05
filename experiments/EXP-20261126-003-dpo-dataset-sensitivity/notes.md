# EXP-20261126-003

Question: does the full-article style movement of authentic-article DPO depend on the particular 12 training articles?

Held fixed: checkpoint 250 as policy and reference, beta 0.1, constant 5e-6, length 896, 24 steps, and the original optimizer and LoRA settings. The two new sets are disjoint from each other and from the original 12 families. Development scores were not used to choose them.

The confirmation panel and the 32-topic test are excluded. Checkpoint 250 stays selected.
