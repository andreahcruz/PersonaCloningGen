# DPO data manifest

Two automatic preference strategies. Chosen text is the authentic train-only article. Rejected text is a generated answer to the same title instruction. These are not human judgments of factual quality. Chosen and rejected articles are not required to state the same facts.

Twelve titles were drawn by stride from the train split after excluding development titles, confirmation titles, the 32-topic test, `blog:1`, and titles marked as guest posts. None of the 24 generated answers were empty, under 40 words, exact copies of the article, or below 0.15 topic coverage.

| Strategy | Pairs | Mean chosen words | Mean rejected words | Mean word ratio |
| --- | ---: | ---: | ---: | ---: |
| Pinned base Llama 3.1 Instruct | 12 | 843.3 | 526.3 | 0.951 |
| Checkpoint 250 | 12 | 843.3 | 549.4 | 1.019 |

Rejected answers are capped at 768 new tokens. Authentic articles are not. `blog:236` has 3,975 words, so length remains a confounder. Training truncates each sequence to 896 tokens and uses the base-rejection strategy. The checkpoint-250 pairs are preserved as the second construction and are not the training objective for this bounded run.

The invalid pair files from EXP-20261115-008 and EXP-20261117-003 are not used.
