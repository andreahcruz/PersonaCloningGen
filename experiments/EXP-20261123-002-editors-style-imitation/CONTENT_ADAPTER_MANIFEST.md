# Content-adapter manifest

No diagnostic adapter was trained.

The style-neutral audit in `NEUTRAL_DATA_AUDIT.md` failed on the frozen eight-document sample. Training a content LoRA on those statements would label ordinary next-token fitting as EDITORS. Checkpoint 250 was not loaded for this purpose and was not modified.

There is no content-adapter hash, no saved LoRA factor, and no persisted content subspace from a real adapter. `config/editors_math.py` can compute the Appendix D input basis once a diagnostic adapter exists. That function was checked on synthetic factors only.
