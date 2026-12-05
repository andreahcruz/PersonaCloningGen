# Blockers

The execution path is no longer the blocker. A Transformers and PEFT load applies the deflation hook during `model.forward`. The Unsloth patched forward still does not.

The data blocker is unchanged. Three JSON audits and one source-anchored audit failed the reading. Those files are not supervision. An extractive sentence can keep a fact and still keep the author's wording, and a fluent paraphrase can still change the fact. Neither is accepted without the frozen reading.

The diagnostic LoRA is not estimated down to a smaller substitute corpus. The paper trains it on the neutral statements for the training collection. Here, the existing eight-document reading has to pass before any of the 1,637 train blogs are scaled. Zero documents are accepted, so the required verified supervision is still the passing audit plus the train documents that audit would then allow.

A later span-copying pipeline, with no language model, kept questions as questions and did not invent dates. It still split "$2.7 Billion" into a false "7 Billion" and left the author's wording in the statements. That file is `raw/claim_pipeline_audit.jsonl`. It is not training data.

The smallest missing piece is an instruction-following extractor stronger than the local Llama 3.1 8B Instruct, or a human-verified neutral set for these same eight documents. Qwen2.5 7B and 14B are not present as weights. No paid API was called. No new extractor run should train until the same eight documents pass a reading.
