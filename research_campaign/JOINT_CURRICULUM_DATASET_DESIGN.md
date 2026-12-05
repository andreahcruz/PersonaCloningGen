# Joint curriculum design

The file is `experiments/EXP-20261201-005-joint-curriculum/raw/joint.jsonl`, SHA-256 `f70f8dc2bbe81a08d891961576b2c46afa93898c9dbf92c44edfc1740a372b81`. It was built from the train split of the execution file. Frozen development and confirmation group ids were excluded. Rows that do not fit in 4,096 tokens with a direct chat template and an end-of-turn token were dropped: 27 blogs and 7 continuations. Nothing kept is a truncated article.

| Kind | Rows | What the target is |
|---|---:|---|
| Authentic persona | 3,966 | The historical instruction and the authentic post |
| Topic label | 356 | The same social post with a closed-vocabulary subject |
| Target-derived realization | 1,728 | The authentic post, with up to three figures from that post required in the prompt |
| Counterfactual capability | 144 | A short non-author answer whose ARR changes with the record |
| Distractor | 24 | The requested company only |
| Missing information | 24 | The sentence that the customer count was not provided |
| Extraction | 24 | An office city copied from the record |

Realization is labeled target-derived. It is not retrieval. Of the 1,728 realization rows, 1,387 contain a dollar amount. Training uses those and skips the percent-only rows. The synthetic companies are not Brindle Harbor, Calden Row, Ashwick Forge, Vesper Lane, Pellucid, Redcedar, or Northwind. The capability system line says the answer is not Jason Lemkin's writing.

A LightRAG or Chroma supervision set was not built. A required fact was not verified in an independently retrieved passage, and this run did not query the indexes. That slice is a gap, not a claim that retrieval was trained.

Visit order round-robins the kinds. Loss is the mean of the four per-example token means, so a short capability row has the same example weight as a blog and a much smaller token weight. The realization blogs are the rows that put a required figure and a long authentic post in the same update.
