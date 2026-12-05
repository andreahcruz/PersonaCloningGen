# Checkpoint 250 pipeline

Entry point: `python -m host_finetune.checkpoint250_pipeline`.

Default, with no extra flags:

- Adapter: checkpoint 250, hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`
- Prompt: original one-line blog instruction
- Retrieval: off
- Persona profile: off
- Format specification: off
- Temperature 0.7, top-p 0.9, repetition penalty 1.15
- Output budget: October blog cap, 768 new tokens
- Window: 4,096

`--format linkedin` and `--format x` switch only the instruction and the October cap (320 and 160). They are labeled `scored_completion_not_validated` and `scored_length_not_validated`.

`--persona` adds `data/persona_profile.json`. `--format-spec` adds the matching block from `formats/format_specs.yaml`. Neither is added unless its flag is set.

`--dense` and `--lightrag` cannot be combined. The command-line tool renders those flags only when a caller supplies a retriever to `generate()`. An empty retrieval result is an error. The other context blocks are not substituted in its place.

`--budget production` selects the later development ceilings (blog 2,008, LinkedIn 551, X 160) and labels them as not the October selector.

Without `--generate`, the command checks the adapter hash, renders the prompt, and counts tokens. It does not load the model. `--generate` loads the QLoRA adapter with the pinned 4-bit Llama 3.1 8B Instruct weights. It does not call Ollama.

The older demo remains `generate.py`. It was not pointed at this adapter.
