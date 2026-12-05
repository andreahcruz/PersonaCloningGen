# Mixed SFT dataset

Authentic rows are `experiments/EXP-20261201-003-mixed-sft/raw/authentic.jsonl`, SHA-256 `9959d7f205a687c42cd8b36e3e5596e044810eba29b79a5772f2ceba2e3fdb54`. Synthetic rows are a separate file and are not in that hash.

Source is the train split of `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl`. The 48 group ids in the frozen development and confirmation topic file are excluded. None of those ids appeared in this train split, so the exclusion removed zero rows. The 64-title panel, the 376 reserved families, and the October social reserves were not opened.

Examples that do not fit in 2,048 tokens with the chat prompt and an end-of-turn token are dropped. That removed 283 blogs and 87 continuations. Nothing that remains is a truncated article.

| Slice | Examples | Supervised tokens | Share of tokens |
|---|---:|---:|---:|
| Historical blogs that fit, capped at 120 | 120 | 113,546 | 0.290 |
| Historical X and LinkedIn | 1,000 | 108,589 | 0.278 |
| Historical continuations that fit, capped at 80 | 80 | 48,412 | 0.124 |
| Historical openings, capped at 160 | 160 | 46,443 | 0.119 |
| Topic-conditioned X and LinkedIn | 356 | 49,252 | 0.126 |
| Same short posts with an optional format note | 200 | 25,074 | 0.064 |
| Total authentic | 1,916 | 391,316 | 1.000 |

The 120-blog cap is there because an uncapped fit set would have been about 1,300 blogs and would have owned the loss. Social historical rows are not capped. Topic rows are the 356 posts with one winning closed-vocabulary theme. Training repeats those topic rows once in the visit order so they are about 30 percent of visits. That is still less than one full pass of the authentic file in 200 steps of four examples.

The optional format note is not a required fact. The target is the authentic post, which does not quote the note.
