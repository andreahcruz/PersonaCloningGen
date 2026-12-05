# Dataset dependencies

Train, validation, and test families stay disjoint. The spent test file is `experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl`, hash `08e291d327c8ac5325d81076be18b48f443a369a1bd22d45d8f998fc203e68e5`. New pilots use validation-owned titles.

| Method | Data it needs | What exists | What is missing |
|---|---|---|---|
| LongForm | Human documents paired with reconstructed instructions | The paper and the train blogs | Inspected reverse instructions. Title restatements are not the target. |
| StyleAdaptedLM | Unstructured style text, then a separate instruction model | The approximate transfer already ran | A protocol that does not repeat that confounded merge |
| TinyStyler | Source text plus a meaning-preserving rewrite and authorship embeddings | Rejected Qwen rewrites | Their embedder and a rewrite set that keeps the claims |
| CharacterBot / APR | Essays, questions, and third-person attributed paraphrases | Admitted train blogs | A checked paraphrase set. An LLM paraphrase is not automatically APR. |
| CharLoRA | The same tasks, with a shared style adapter and task adapters | One LoRA recipe | The paper’s update rule and a multi-adapter trainer |
| AuthorMix | More than one lawful author | The paper and one author corpus | A second lawful author |
| RAGs to Style | A profile index embedded by Wegmann et al. (2022) | Revision `d7d0f5ca`, 1,642 train openings, pilot complete | Flan-T5 training, if a full reproduction is required |
| Persona-Plug | All of a user’s history through their embedder | The same index | Their embedder, and a ban on retrieving the prompted article |
| PersonaRAG | Interaction history for user agents | None for this author | The agent-state design and the paper’s inputs |
| RAFT | A supporting document and distractors | The dense index | A distractor builder that does not use the scored article as the gold |
| LightRAG | The existing graph | Partial index, 2,713 of 13,140 eligible | A checkpoint-250 cross, only after it is scheduled as its own experiment |
| Ontology RAG | Admitted typed claims | ONT-01 contracts, zero admitted documents | Human admission |
| DPO / ASTRAPOP | Style contrast with the claim held fixed | Invalid pair files | A new pair build |
| Chen prompts | The paper’s prompt text | The prose of the three conditions | Figure 1, Table IV, and the appendix, which are not in arXiv v1 |
| StyleVector / Konen | Exemplar activations from train text | Konen lambda 1.0 is measured. StyleVector’s screen stands for its pairs. | A smaller Konen coefficient, and claim-preserving neutral rewrites before another StyleVector run |
