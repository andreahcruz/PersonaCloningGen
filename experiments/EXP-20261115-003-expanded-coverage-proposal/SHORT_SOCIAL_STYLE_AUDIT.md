# Short social posts

The 12-word X floor and the 50-word LinkedIn floor are not style tests. This audit scores the 4,317 X posts and 1,197 LinkedIn posts below those floors with separate flags. The row file is `raw/short_social_flags.jsonl`.

## Flags

| Flag | X and LinkedIn combined |
| --- | ---: |
| Below the floor | 5,514 |
| Confirmed target author | 3,996 |
| Target author mentions someone else | 1,497 |
| Third party | 21 |
| Style accept | 3,804 |
| Link dependence | 1,606 |
| Promotion or announcement | 38 |
| Incomplete or fragment | 35 |
| Missing context | 10 |
| Authorship reject | 21 |
| Contains a question | 811 |
| Mechanical topic-ready, no model topic | 2,787 |

Style accept means the existing attribution function calls the post the author's, and the body is not a link pointer, a promotion, a fragment, or a line that only points at missing context. A question such as a one-line hiring or sales question can pass. "Oy" plus a link cannot. The mechanical topic-ready flag means the post also has at least 8 words and no URL. It is not a topic label.

## Split ownership

EXP-007 already tried to recover a split for every cleaned row from the official assignment file, exact text, and source identity. All 5,514 below-floor posts remained unresolved. None is an official train, validation, or test row. This audit does not put them in train by default.

For the 3,804 style-accepted posts, `assign_groups` was run on that pool alone, with each source id as its own title so a shared prompt could not merge unrelated posts. Exact and near-duplicate bodies still merge. The resulting shares are a proposal, stored on the flag rows as `proposed_split`. They are not written back to the official split.

| Format | Proposed train | Proposed validation | Proposed test |
| --- | ---: | ---: | ---: |
| X | 2,128 | 266 | 266 |
| LinkedIn | 915 | 114 | 115 |

Same-medium exact copies of an already owned document would have been recovered by EXP-007. These rows were not. A cross-medium near-duplicate pass against validation and test was not rerun, so the proposal is not yet safe to admit. Until that check is done and the proposal is accepted as a split file, the training count from short posts is zero.

No X row in the cleaned file had `is_repost_or_quote` set, and none of these short rows was counted as a repost.
