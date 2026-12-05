# Official model manifest

Repository `tinystyler/tinystyler`, revision `2a879107b2ec342e57170b82cdc344d5179fa32b`. The loader source was read before use. It was not executed. Its `torch.load` call is not `weights_only`, and its reranking path imports LUAR with `trust_remote_code`. This run loads the state dict with `weights_only=True` and does not load LUAR.

| File | SHA-256 | Bytes |
|---|---|---|
| `tinystyler_model_weights.pt` | `8b60d2c32bb46fc0ffe3329a48c3664a794f1c195257365d5dc3753732ea6acd` | 3,136,036,422 |
| `tinystyler_sim_model_weights.pt` | `4e1539f2b9129318f7037554fbdd8c95d9f30351f0a81987210043e7ebf2376a` | 3,136,036,422 |

The base model is the local `google/t5-v1_1-large` revision `a98b0fcd0b8137ded40cdf0c0cf0ee884e7c9726`. The projection is 768 to 1024, taken from `config.d_model`. STYLE embeddings are `AnnaWegmann/Style-Embedding` revision `d7d0f5ca829316a8f5695e49dfce80b86db5e76c`, mean-pooled without an extra normalization module.

The C: drive had no room for a second 3 GB file. Unused Flax and TensorFlow copies of T5-v1.1-large were removed, and the similarity weights were stored on D:. The PyTorch T5 weights were kept.
