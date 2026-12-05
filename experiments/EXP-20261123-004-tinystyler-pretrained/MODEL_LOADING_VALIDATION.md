# Model loading validation

Both checkpoints load with 562 keys, no missing keys, and no unexpected keys. `proj.weight` is `(1024, 768)`. A zero style vector and the train-only style vector differ after the projection: maximum absolute difference 0.432 for TinyStyler and 0.449 for TinyStyler-Sim. Repeating the first 16 sampled tokens with seed 42 is identical for each checkpoint.

Decoding is the README path: temperature 1.0, top-p 1.0, 128 new tokens, seed 42. The LUAR and mutual-implication reranker was not run. The two checkpoints use the same generate call. Their difference is the weight file, not a second inference procedure.
