# Content-matched style contrasts

Question: can a neutral rewrite of an authentic passage hold the content still enough that a lightweight model would have to use authorial style to tell the sides apart?

Held fixed: checkpoint 250, the expanded adapter, the October evaluator, the split files, and the EXP-20261117-001 generations. No generator training. The family partition and the pair thresholds were written in `config/gates.json` before the labels were used.

The draw is 150 train-only passages, one per family, after gold-overlap, headline-overlap, validation, test, and development-question exclusions. Qwen 2.5 14B produced the rewrites in 424.7 seconds. The frozen gate fails: 15 suitable, 4 of them held out. No classifier, second rewriter, or reranker was trained or run.

The mean shared word run is 10.8, so many rewrites still contain an authentic phrase. That is the main confound. Each recorded seed is the first four bytes of `sha256(pair_id:attempt)`, read as a big-endian integer. The prompt string itself was not stored on the rewrite rows.
