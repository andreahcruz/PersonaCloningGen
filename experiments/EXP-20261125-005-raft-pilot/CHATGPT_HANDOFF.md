# Handoff

TinyStyler author fine-tune `eec0e0bb9d377be908d997f3672585a660d3d8d322c90f1df283799152cdd127` did not improve the six-passage style score: 2.555 versus 1.634 for the official checkpoint.

The STYLE reward prefers a three-word fragment, cosine 0.376, over the full sentence, 0.241. No ASTRAPOP policy was trained.

The RAFT pilot adapter is `0d66046113275770636ac81d5636238d8dd314dcb1d4e0520def1d45e9cc721a`. On eight train questions it overlaps the oracle more than checkpoint 250, 0.825 versus 0.696, and overlaps distractors less, 0.013 versus 0.191. That is an evidence measurement, not a style result.

AuthorMix still needs the paper's multiple source-author adapters. Critique-Post-Edit was not trained; repeating the old one-step critique prompt would not be the published method. Checkpoint 250 remains selected.
