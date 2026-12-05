# Confirmation eligibility audit

Checked on 2026-11-26. No model was loaded, trained, generated, or scored. Article bodies were not printed. Checkpoint 250 `adapter_model.safetensors` still hashes to `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. The original 12-pair DPO directory still hashes to `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025`.

The panel is the 24 `stage: confirmation` rows in `experiments/EXP-20261120-002-reverse-instruction-sft/FROZEN_EVALUATION_TOPICS.jsonl`, file SHA-256 `f032f58e84205c2e564f9fb058a2312d9c3a8a84105709816dc0c845328c3d46`. There are 12 conventional titles and 12 Dear SaaStr titles. Each row is one admitted validation blog and one family. The ids are `blog:1186`, `blog:1189`, `blog:1207`, `blog:1210`, `blog:1220`, `blog:1224`, `blog:1227`, `blog:1231`, `blog:1239`, `blog:1246`, `blog:1248`, `blog:1250`, `blog:1373`, `blog:1402`, `blog:1423`, `blog:1436`, `blog:1438`, `blog:147`, `blog:1473`, `blog:1569`, `blog:1613`, `blog:167`, `blog:1689`, and `blog:169`.

`build_visits.py` built the panel by sorting admitted validation blogs within each stratum and taking the slice that starts at offset 12. Development is the slice that starts at offset 0. That cut was made before any confirmation generation. It was not chosen from a score.

## What is documented as absent

These checks were rerun for this audit.

- No confirmation id or family is in the 24 development rows or in the 32-topic test.
- No confirmation id or family is in `experiments/EXP-20261111-010-multitask-training/config/execution_dataset.jsonl`, including the first 4,000 executed visits. The all-blog manifest marks all 46 confirmation visits `seen_as_complete_by_checkpoint_250: false`.
- No confirmation id is in the 12-pair DPO files `selected.jsonl`, `pairs_base.jsonl`, `pairs_checkpoint250.jsonl`, `generations.jsonl`, or `metrics/scored.jsonl`. The selector excluded every id in the frozen topic file, including confirmation. The later 32-pair extension also excluded those ids.
- No confirmation id is in the reverse-instruction visit files or in `PAIRED_GENERATIONS.jsonl`. `CONFIRMATION_RESULTS.md` in that experiment says confirmation was not executed.
- The first 40 unchanged train blogs used by `load_reference_texts` do not include a confirmation family. The October style and perspective profiles are train profiles.
- Both on-disk train-only Chroma databases, `chroma_lemkin_train_only` and `chroma_lemkin_train_only_v2`, contain none of the 24 ids or family ids. The relabel split that feeds that index marks every confirmation-family row as validation. Searched LightRAG files under `artifacts/lightrag` also contain none of those identifiers.
- Against 1,642 admitted train blogs, no confirmation body has the same SHA-256. The highest word Jaccard is 0.3765. The highest trigram cosine is 0.3282. Both are below the project's 0.75 and 0.80 near-duplicate cuts. The historical family assignment also places every confirmation chunk in validation: 38 rows in the repaired split and 33 rows in the relabel split, with no train row.
- No gold-topic title reaches word Jaccard 0.50 against a confirmation title.
- No confirmation id appears in a paraphrase file, an AstraPOP reward file, or a DPO preference file other than as an identifier that the training selector was required to skip.

## Documented exposure that does not train these two adapters

Sharing the validation partition with the development topics is a split fact. It is not, by itself, evidence that these 24 articles were training text for checkpoint 250 or for the 12-pair DPO adapter.

The unused reverse-instruction reservation is an administrative hold. `MODEL_SELECTION.md` allowed confirmation generation only after a development gate. Neither reverse-instruction arm cleared that gate, so that stage never ran. The reservation is retired only by `CONFIRMATION_REASSIGNMENT_PROPOSAL.md`.

Other records do touch the articles:

- `EXP-20261117-006` trained the all-blog adapter on all 24 as complete articles, plus 12 continuation visits and 10 opening visits. That adapter is not an arm of this comparison. Its own notes already say those validation blogs are not holdouts for that adapter.
- `EXP-20261116-003` put four of the articles (`blog:1210`, `blog:1220`, `blog:1231`, `blog:1246`) in `validation_rows.jsonl` and computed epoch validation loss. They are not in that run's `train_rows.jsonl`. The training arguments do not load the best validation checkpoint. The resulting adapter did not replace checkpoint 250.
- `EXP-20261111-006` wrote seven confirmation bodies into a rejected training candidate. That run recorded zero optimizer steps.
- Twelve families already have checkpoint 250 generations in other experiments. One is conventional (`blog:1186`). Eleven are Dear SaaStr: `blog:1373`, `blog:1402`, `blog:1423`, `blog:1436`, `blog:1438`, `blog:1473`, `blog:1569`, `blog:1613`, `blog:167`, `blog:1689`, and `blog:169`. The sources are the retrieval-crossover screen and confirmation (`EXP-20261119-001`), the retrieval-conditioned confirmation panel (`EXP-20261119-002`, seven of these ids), and the four-title prompt pilot (`EXP-20261114-005`, two of these ids). Those runs did not score the 12-pair DPO adapter. The prompt pilot did not replace the one-line instruction.
- Five of those families have stored dense-retrieval traces in `EXP-20261119-001`. The traces are queries. The train-only indexes do not contain the confirmation documents, so those hits are other documents.
- Eleven confirmation bodies were stored as `stage_role: calibration` targets in `EXP-20261120-001`. The October evaluator was not edited. The scored style-first panel was eight development titles, and that experiment's confirmation stage was not generated.

The twelve families with no prior checkpoint 250 generation in the scanned experiment files are `blog:1189`, `blog:1207`, `blog:1210`, `blog:1220`, `blog:1224`, `blog:1227`, `blog:1231`, `blog:1239`, `blog:1246`, `blog:1248`, `blog:1250`, and `blog:147`. Four of those were still validation targets for `EXP-20261116-003`.

## Uncertain provenance

- Llama 3.1's public pretraining may include SaaStr pages. Local files cannot show that either way. The same limit would apply to any later public SaaStr crawl.
- The legacy `lemkin_content` database is not on disk at `host_finetune/output/chroma_lemkin_content`, so this audit cannot search it. The locked comparison has retrieval off.
- The near-duplicate screen is lexical. It does not prove that a confirmation article is semantically unlike every train article. The largest observed overlap is well under the project's duplicate cuts.
- Early complete-source validation files contain confirmation-family chunks on the validation split only. This audit did not replay those trainers. It did not find those families on a train split.

## Recommendation

The 24 confirmation families can support one comparison of the pinned base, checkpoint 250, and the original 12-pair DPO adapter. They were not training text or selection data for those two adapters. They are not a claim that no earlier experiment ever read the articles. The comparison has to keep the exposures above in the report, use the prospective rule in `DPO_VALIDATION_PROTOCOL.md`, and run once. A new corpus is not required for this comparison.
