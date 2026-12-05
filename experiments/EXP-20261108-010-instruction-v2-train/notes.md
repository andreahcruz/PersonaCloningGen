# Matched v2 instruction training

Question: does independent instruction construction change held-out writing relative to the original instruction, under matched targets and optimization?

Control trains first, then independent, on one RTX 5070 Ti. Frozen datasets, seed 42, and the v2 protocol stay unchanged. Training loss does not select a winner.

## Training outcome

Both arms completed 1,130 optimizer steps and two epochs. Dataset hashes were unchanged. Selected checkpoint for each arm is the minimum validation loss, which was step 1130.

| Arm | Train loss | Val loss 400 | Val loss 800 | Val loss 1130 | Wall time |
|---|---:|---:|---:|---:|---:|
| control | 2.135 | 2.319 | 2.281 | 2.276 | 1.66 h |
| independent | 2.196 | 2.335 | 2.296 | 2.291 | 1.53 h |

Per-medium validation loss matches overall validation loss because every row is blog. Adapters opened as 448 tensors, 167,832,240 bytes each. The runs are directly comparable. The lower control loss is not a winner.

## Paired evaluation

Judge v3 scored all 5,490 cells. None were empty and none were excluded. The published interval uses the first appended score for each arm, prompt, and seed. A second judge process overlapped the first and wrote 5,429 extra rows; 238 of those second scores disagreed. Those later rows remain in `raw/judged.jsonl` and are not in `metrics/paired_eval.json`.

Complete-post writing, the primary comparison, does not show an independent-instruction improvement. The paired difference (independent minus control) is -0.009, with a 95% group interval from -0.092 to 0.073. Opening and continuation intervals also include zero. Factual support was not scored. Neither adapter was merged or deployed.
