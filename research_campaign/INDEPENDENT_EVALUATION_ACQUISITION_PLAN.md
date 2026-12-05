# Independent evaluation acquisition plan

No new Lemkin corpus was admitted in this session, and no candidate was scored on new text.

## What is already inside the project

The cleaned blog file `data/cleaned/jasonlemkin_blog.jsonl` has 3,466 rows and 3,466 distinct URLs. Dates run from 2018-11-13 through 2026-03-26. The family split in `experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl` already assigns those documents: 2,094 train, 677 validation, 676 test, and 19 unresolved. A URL that is only new relative to the 1,637 style-transfer sequences can still belong to that family split, to checkpoint 250's 4,000 training visits, to the 1,829 included train blogs, or to the train-only dense index of 21,193 documents.

The closed sets stay closed:

- 24 development titles in `FROZEN_EVALUATION_TOPICS.jsonl`
- 24 confirmation titles in the same file
- the consumed 32-topic test in `FROZEN_TEST_SAMPLE.jsonl`
- the 30-topic gold file, which is a comparison benchmark rather than an untouched final test

Validation and test rows in the family split are not a newly discovered public corpus. They already live in the local file and must not be opened to make a fresh panel.

## Live check

A request to `https://www.saastr.com/author/jasonlemkin/` on 2026-11-25 did not return a page. The connection closed. No post-scrape articles were saved, indexed, or scored. The local scrape stops on 2026-03-26, so posts after that date remain the only plausible unused public source, and they have not been collected.

## Protocol for a later crawl

1. Freeze the candidate configurations before any new reference is read by a scoring script.
2. Save the crawl only under `D:\hf-models\quarantine\lemkin-independent\`, outside the repository, the Chroma collections, and every BM25 builder.
3. Reject a document when its URL, title, or near-duplicate body appears in the raw blogs, the cleaned blogs, the family split, the train sequences, `included_train.jsonl`, checkpoint 250's execution rows, the development or confirmation topics, the 32-topic test, the 30-topic gold file, the synthetic paraphrase and preference files, or a retrieval snapshot. A different URL is not independence.
4. Keep a source-family check: the page has to be a Jason Lemkin SaaStr article, or an explicit same-author republication, before it can enter the quarantine manifest.
5. Leave the quarantine unread by development agents. Do not use it for reward text, prompt wording, intervention calibration, or training.
6. After the candidate list is frozen, copy one manifest into a new `experiments/EXP-*` directory and run one comparison. Do not iterate on that panel.
