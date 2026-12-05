# Pipeline consolidation handoff

Experiment: `experiments/EXP-20261121-002-pipeline-consolidation`. Checkpoint 250 was not modified. Hash `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No training run. The final blog test was not used. `generate.py` still calls Ollama.

1. Yes. The checkpoint-250 QLoRA adapter generates through `python -m host_finetune.checkpoint250_pipeline`. A 16-token smoke at seed 250 was reproducible. The Ollama demo models were refused.
2. The default blog prompt, the persona block, and the format spec render independently. Dense retrieval on `lemkin_train_only` (21,193 documents) works alone and together with an 8-token generation. LinkedIn and X prompts render and are labeled unvalidated. The default LightRAG directory has 3 documents and was not queried. The 2,871-document expanded store is on disk and was not queried live.
3. The 4,000 executed visits are 1,600 complete articles (2,047,689 tokens), 800 openings (226,859), 600 continuations (603,320), 300 LinkedIn posts (76,477), and 700 X posts (32,112). Total supervised tokens: 2,986,457.
4. The social half is two generic prompts. 1,096 documents are repeated across complete, opening, and continuation tasks. 350 complete articles do not end as a sentence. 15 executed documents still show guest or interview markers. Blog topic strings are titles. Social topic strings are not topics.
5. Not with the methods tried here. Twelve extractive pairs preserve meaning because they do not change the text. Four Llama 3.2 rewrites all fail at least one meaning check.
6. The blocker is the neutral side. Marker deletion leaves the author wording in place. A local paraphrase drops a name, a qualification, a number, or the argument. Those pairs were not cleared for training.
7. Content-preserving style transfer is the objective that has not already been run. It is not feasible on the current pairs. Mixture rewrites and a staged schedule have already been measured on this file and did not replace checkpoint 250.
8. Do not start a GPU training run. The next preparation is a human check of neutral-to-author pairs. It is not another title-only epoch.

Status of this work: the entry point is implemented and the smoke tests passed. The mixture counts and the pair audit are measured. Style-transfer training, a live LightRAG query, and any new evaluator are proposed only. No adapter was promoted.
