# Independent evaluation corpus

Date 2026-11-29. Article bodies stayed in `D:\hf-models\quarantine\lemkin-independent\`. They were not added to a training file, a retrieval index, or the October style profile. The confirmation panel, the 32-topic test, and the 30-topic gold file were not generated. Their identifiers were used only as exclusion keys.

## Acquisition

The local cleaned blog scrape ends on 2026-03-26. The earlier sitemap pull listed 551 public URLs with a last-modified time on or after 2026-03-27 that were absent from the raw and cleaned URL sets. Those pages were fetched. 551 returned a ledger row. 449 have the public byline link `rel="author"` to `/author/jasonlkn/` with the visible name Jason Lemkin. 102 do not and were rejected.

## Exclusion

Known URLs and normalized titles came from the cleaned blogs, the raw blogs, the development and confirmation topic file, the 32-topic test file, the 30-topic gold file, and the three preference-pair files. Exact URL matches among the fetched pages were 0. One fetched page matched a known title. Four pages were outside 250 to 12,000 words.

Near-duplicate rejection uses a 32-permutation MinHash of 8-word shingles against all 3,466 cleaned blog bodies. Estimated Jaccard at or above 0.2 rejects the page. Six pages failed that test. This estimate can miss a light rewrite, and it can flag a page that shares a long repeated passage. It is the check that was fixed before the panel was drawn.

After removing candidates that repeat one another at the same Jaccard line, 440 families remain. `Random(29848)` shuffled their URLs. The selection panel is the first 64. The other 376 are reserved for a later integrated-system evaluation and are not generated in this experiment.

## What this panel is not

It is not a sample from the old validation or test split. It is not the consumed confirmation set. A later edit to an old post could still receive a new sitemap URL and pass MinHash if the wording moved enough. The byline check is the page's author link, not a manual authorship review.
