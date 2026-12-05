# Next executable methods

Checked against `research_campaign/METHOD_REGISTRY.md` and the teammate list in `handoffs/colab_research/AUDIT.md`. Teammate-owned ids are M-APR, M-ZEROSTYLUS, M-PERSONARAG, M-RAGS-STYLE, M-LIGHTRAG, M-ONTOLOGY, M-CHEN-PROMPT, M-ELICIT, M-LOGIC, and M-PERFINE. They were not started.

| Method | Next step |
|---|---|
| M-LONGFORM, M-STYLEADAPTED, M-STYLEVECTOR, M-KONEN, M-DENSE, M-TINYSTYLER inference | Already measured. Do not rerun those settings. Konen's recorded lambda-1.0 result stands. A smaller lambda would be a new inference run, and it was not started here. |
| M-EDITORS | Real-model deflation is validated. Neutral corpus is blocked. The Qwen branch in this experiment is closed. Needs human-verified neutral statements, or a different extractor that passes the same eight documents. |
| M-TINYSTYLER fine-tune | Needs meaning-preserving paraphrase pairs. The rejected PEGASUS file is not that set. |
| M-RAFT | Needs questions whose single figure is supported by the oracle sentence. The template in `metrics/raft_pilot_sample.json` failed that reading. Do not train on it. |
| M-AUTHORMIX | Needs the ten Gutenberg author adapters, meaning-preserving paraphrases, disjoint target and source authors, and the Toward plus mutual-implication reward. |
| M-DPO | Needs pairs whose negative changes style and keeps the claim. Do not train on the invalid pair files, and do not treat a model preference as verified. |
| M-ASTRA, M-CPE-RL | Need a meaning check and a real reward or critique annotation. Do not train on an unvalidated reward. |
| M-CHARLORA, M-CHARACTERBOT | Need a speaker-checked APR set. The eight-row attribution sample is not that set. |
| M-PPLUG, M-DSPA, M-PREDICT-STEER, M-PREDICT-LORA | Need a model that is not local: the user embedder, an SAE, or the author-embedding network. |
| M-GLASS, M-LOGIC, M-PERFINE, M-CHEN-PROMPT | Blocked on the missing paper or the missing prompt strings. Teammate-owned where listed above. |
| M-LIU-PEFT | Needs an implementation of name masking. Not started. |
| M-PATEL, M-MIRALLES | An embedder and an attribution score, not a generator. Not started. |
| M-CONTRAST-ABSTRACT | Needs the same content-matched neutral set EDITORS lacks. |
| M-PANZA | A blog corpus is not the paper's email archive. |

No workstation method is ready for validated training on the data checked in this sprint. The deflation implementation and the completed inference runs stay as they are. Checkpoint 250 was not modified.
