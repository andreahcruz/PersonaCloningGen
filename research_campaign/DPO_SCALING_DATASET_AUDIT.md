# 128-pair dataset audit

The triples are frozen in `research_campaign/DPO_SCALING_128_PAIRS.jsonl`. SHA-256 of the canonical JSON rows is `2bbec86047d2fda69a8f27e94bf53f4b4726444e64705751a1af35de795c6b36`. Sampling seed 298128. The original 12 pairs were forced in. The other 116 were a stratified draw, not a document-id prefix.

## Coverage

128 articles, 128 source families. All 128 appear in checkpoint 250's blog SFT. None of this set is new material relative to that supervised run. Fourteen ids also appear in earlier DPO files: the original authentic-DPO run, the 32-pair extra file, the dataset-sensitivity pairs, and the content-matched pairs. Thirteen rejected responses were reused from the pinned-base contract. One hundred fifteen were generated for this phase.

## Distributions

Corpus format share is 94.3 percent conventional and 5.7 percent Dear SaaStr. The frozen set is 120 conventional and 8 Dear SaaStr, 93.8 and 6.3 percent. Length tertiles use word-count edges 533 and 1,024. The set has 44 short, 44 medium, and 40 long. Date tertiles split the eligible families at 2023-06-03 and 2025-04-25. The set has 42 early, 42 middle, and 44 late. A controlled topic field is unavailable because the ledger topic repeats the title. Coarse title keywords, which were not used for sampling, put 74 articles in "other", 21 in sales, 19 in AI, 6 in fundraising, 4 in hiring, and 4 in customer success.

A few Dear SaaStr cells in the three-way cross contain only one remainder family. Those cells received zero seats at this sample size, so the draw did not add singleton strata. Four Dear SaaStr cells received one or two seats.

## Length, stopping, and supervision

Chosen completion tokens, including a natural end-of-turn token when it fits: minimum 153, median 1,012.5, 90th percentile 2,269, maximum 5,069. Rejected completion tokens: minimum 372, median 677, maximum 769. The median chosen-to-rejected token ratio is 1.43. The maximum ratio is 9.60. Two chosen articles are truncated at the 5,137 ceiling, so 126 chosen sequences end with the supervised end-of-turn token and those two do not. No rejected sequence is truncated at that ceiling. All 128 rejected sequences end with an end-of-turn token.

Of the 115 new rejections, 88 stopped at end of turn and 27 hit the 768-token cap. The 13 reused rows do not store a stopping reason. The 768-token cap remains, so rejected articles are shorter than many authentic articles.

## Style of the training responses

October style distance, lower closer to the author profile: chosen mean 0.711, rejected mean 1.790. Perspective: chosen mean 0.639, rejected mean 0.689. These distances describe the frozen pairs. They were not used to select articles or rejections.

## Held-out families

The ledger still has 1,035 validation or test families outside the development and confirmation exclusion keys and outside this training set. That count does not establish an unseen source family. The 30-topic gold file was not opened.
