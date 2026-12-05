# Auxiliary-exposure ablation

Approved comparison against EXP-20261111-010 checkpoint 250.

The frozen 4,000-visit order is kept. All 1,600 complete-article rows are unchanged, including EchoSign and Adobe Sign articles. The replaced visits are 49 openings, 33 continuations, 4 X posts, and 3 LinkedIn posts. Replacements come from the admitted training pool, keep the original target for that task, and are not already used in the same task or the same source family.

69 replacements are additional short views of documents already trained as complete articles. 20 are documents that were not complete-article visits. Supervised tokens change from 2,986,457 to 2,979,671. That confounding is recorded in `metrics/dataset_diff.json`.

No second loss, topic relabel, or epoch is combined with this run.
