# TinyStyler author-specific fine-tune

`EXP-20261125-003-tinystyler-finetune` continued the published TinyStyler checkpoint for 60 AdamW steps at learning rate 1e-5. This is an author-specific adaptation. It is not the authors' original training schedule.

The style vector is the mean Wegmann STYLE embedding of the five train excerpts already frozen in `EXP-20261123-004`. Those excerpts are not training targets. The projection is 768 to 1024. The first step had gradient norm 8.09, projection-gradient absolute sum 397.8, and a projection-weight L1 change of 7.09.

Training pairs are 128 complete train-only sentences and PEGASUS paraphrases. Development, confirmation, the 32-topic ids, `blog:1`, and the five style excerpts were excluded. Mean token Jaccard is 0.567. Mean missing digit sets per pair is 0.297. Mean new digit sets is 0.008. No pair was dropped as unrelated. Number changes were measured and kept.

The official source weights remain `8b60d2c32bb46fc0ffe3329a48c3664a794f1c195257365d5dc3753732ea6acd`. The trained state dict is `eec0e0bb9d377be908d997f3672585a660d3d8d322c90f1df283799152cdd127`, stored at `D:\hf-models\tinystyler\author\EXP-20261125-003\tinystyler_author.pt` because the C: drive had no room for the full checkpoint. An incomplete file from the first save was deleted. Peak allocated memory was 15,700 MiB.

## Six frozen passages

October style, lower closer: original 2.529, official TinyStyler 1.634, TinyStyler-Sim 1.744, author fine-tune 2.555. Perspective is 0.878, 0.881, 0.821, and 0.878. Mean words are 20.0, 49.0, 55.8, and 17.7.

The official checkpoint reproduces the earlier 1.634. The author fine-tune does not improve style. It stays near the unmodified input and shortens the rewrite. It drops source numbers on three of six inputs and adds the unsupported phrase "told Science" plus a states claim. The official outputs still add unsupported details, including 20-24 months, an Art Museum, New York City, and 2013. Those short scores are not compared with checkpoint 250's full articles. No title-to-rewrite pipeline was run.
