# Datasets and splits

Hashes below were recomputed while building this package. Line counts are physical JSONL lines. "Tracked" means `git ls-files` listed the file. Untracked files have to be copied with the checkpoint export or placed under `COLAB_ARTIFACT_ROOT`.

| Dataset | Path | Lines | Tracked | SHA-256 |
|---|---|---:|---|---|
| Raw blogs | `data/jasonlemkin_blog.jsonl` | 3,502 | yes | `8492ef11acacd767ce6bcdbdf6215467b6ba74d3e57dc50ffcd0af7deebc34a8` |
| Cleaned blogs | `data/cleaned/jasonlemkin_blog.jsonl` | 3,466 | yes | `07dc0623f567ec5e05cee71b3577e62be143ddf651bec4257b9955593f2a7bab` |
| Family split | `experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl` | 31,329 | yes | `1e3ae21d2dd857c097b8d6816bb0941376d3f6719d142bd0f78a8c1848a8b3f6` |
| Included train blogs | `experiments/EXP-20261118-001-controlled-blog-sft/raw/included_train.jsonl` | 1,829 | no | `1ca427cfcbd087a908af0cd7b38abfbe6efeaca13bc0128d17bf7575b9c75961` |
| Checkpoint-250 rows | `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl` | 4,016 | no | `ff0a5894b2ec8aa7990509082338550bc5640cf36f29f54b060419b5b7816922` |
| 30-topic gold | `data/openai_ft/lemkin_gold_eval.jsonl` | 30 | yes | `d7c4f997899e28f28eb3ea9aa3417857da6f0666acbf72fd8ac31422034e520e` |
| 32-topic test | `experiments/EXP-20261118-001-controlled-blog-sft/FROZEN_TEST_SAMPLE.jsonl` | 32 | no | `08e291d327c8ac5325d81076be18b48f443a369a1bd22d45d8f998fc203e68e5` |
| Persona profile | `data/persona_profile.json` | 149 | yes | `a9e9831e58218496bd1d195e1f360a0245c6a99fb4f5f15bb6e6a68086b3f513` |

The family split is the assignment for the 3,466 cleaned blogs: train 2,094 documents (1,947 families), validation 677 (675), test 676 (674), and 19 unresolved rows. The later relabel split is a different file and is not this assignment.

The 1,829 included train blogs are the controlled subset (1,775 families). Validation and test blogs are not in that file.

Checkpoint 250's executed visits are the 4,000 train rows in `execution_dataset.jsonl`. None of the frozen validation or test prompt ids were in those visits, according to `experiments/EXP-20261118-001-controlled-blog-sft/SPLIT_LINEAGE_AUDIT.md`.

Train-only dense retrieval, collection `lemkin_train_only`, has 21,193 documents. Authority: `experiments/EXP-20261004-009-dense-rag-v1/metrics/corpus.json`. The Chroma server is not part of Colab. Rebuild a local index from train-owned ids if a method needs dense retrieval, and record the embedding model.

Gold-family exposure: `EXP-20261108-003` found 184 train, 16 validation, and 4 test gold-family rows. The 30-topic file remains a comparison benchmark, not an independent final test.

Do not create a new split in this package. A development subset must list its ids and must not include the 32-topic test.

Human topic labels from `EXP-20261115-007` are not human-approved. Do not promote them.

Embeddings for RAGs to Style depend on the Wegmann encoder. They are not vendored here. LightRAG graph files stay on the workstation until exported.
