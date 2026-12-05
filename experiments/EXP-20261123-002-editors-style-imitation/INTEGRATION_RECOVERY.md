# Integration recovery

The Unsloth patched QKV forward still ignores a module pre-hook. That path was not monkeypatched, and the installed Unsloth package was not changed.

The usable path is a fresh process that imports Transformers, PEFT, and bitsandbytes only. On that path the pre-hook runs inside `model.forward`, strength 0 preserves logits, and a nonzero projection changes them. Gradients reach the style adapter under gradient checkpointing. Details and the cache comparison are in `REAL_MODEL_DEFLECTION_TESTS.md`.

This resolves the execution blocker for a future diagnostic basis. It does not resolve the data blocker. The rejected neutral statements were not used, and no EDITORS adapter was trained. `metrics/transformers_smoke_basis.pt` is a synthetic basis.
