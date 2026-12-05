# Overnight execution log

Run id: 20261122T1813Z

## Instruction synthesis

- 2026-11-22 18:09Z: 24-row LongForm formal template on the frozen train articles. The model narrated around the instruction. File kept at `experiments/EXP-20261122-005-content-reverse-sft/raw/content_instructions_v1.jsonl`. Not used for training.
- 2026-11-22 18:11Z: repaired prompt adds Panza's "just enough information" requirement and asks for the instruction only. 24-row audit: 22 body-specific, 2 invented numbers, 7 rows with a copied 8-gram. Audit kept at `metrics/instruction_sample_audit_v2.json`.
- 2026-11-22 18:13Z: full generation of the remaining 1,805 train articles started. Checkpoint 250 is not loaded. Validation and test bodies are not read.

## Other work while the GPU is busy

- CharLoRA composition check passed: `research_campaign/code/charlora.py`.
- CharacterBot Table 14 was transcribed. The English adaptation is in `experiments/EXP-20261122-006-apr-pilot/config/apr_prompt.py`. No APR generation yet.
- StyleAdaptedLM's published merge is `W_instruct + ΔW(style | base)`. The local base weights are the 15 GB Llama 3.1 8B snapshot. A full-precision average of base and instruct is not being run. No style adapter has been trained this session.
