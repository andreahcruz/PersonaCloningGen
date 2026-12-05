# Handoff

1. The authoritative split for the 3,466 cleaned blogs is `experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl`, SHA-256 `1e3ae21d2dd857c097b8d6816bb0941376d3f6719d142bd0f78a8c1848a8b3f6`. Documents are train 2,094 (1,947 families), validation 677 (675), test 676 (674), and 19 unresolved rows with no family id. The later relabel file and any earlier workbook are different assignments.

2. The title-overlap correction added the 215 recoverable blogs whose historical split is train. The recovered file has 434 rows: 215 train, 108 validation, 111 test. The older sentence that said 112 test documents does not match the source IDs. Validation and test recoveries stayed out of training.

3. Training used 1,829 authentic train-owned blogs in 1,775 families. That is the previously admitted train blogs, minus five session roundups and 23 within-train near-duplicates, plus the 215 recovered train blogs. The visit file has 3,430 rows and SHA-256 `83f55df4c82623a7ffe422fcbd68a35bc295d6fcf42101558f1ab4950776718a`.

4. The evaluated optimizer checkpoints are steps 50, 100, 150, 200, and 215. Hashes are in `SELECTED_CHECKPOINT.md`.

5. Training loss fell from 2.318 in the first 50 steps to 2.025 over steps 151–215. Validation style was worse at step 50 and then stayed near checkpoint 250. Perspective did not show a reliable gain with more updates.

6. No checkpoint won validation. Step 215 was closest and still failed the frozen 0.05 improvement rule. Its intervals include no difference, and Dear SaaStr source copying rose.

7. The frozen test sample was not run. There was no selected candidate to test, and the test was not used to choose a replacement.

8. The new adapter is not demonstrably better than checkpoint 250.

9. Checkpoint 250 should remain the selected model. Do not promote `2f1fa7001d63e3a13affcc1150201572a04209c2a2feaa48cd0dd9d6b8869702`.
