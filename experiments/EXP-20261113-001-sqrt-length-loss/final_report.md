# Square-root length loss

Training status: PASS. Final checkpoint: `adapter/checkpoint-250`. Adapter sha256: `fab0626d84bff0fdd16164c1b4114f26926822684299280deefb0d9ebea7f752`. The separate best copy is the same file. Recovery checkpoints 200, 225, and 250 remain.

The run used a fresh rank-16 adapter, the frozen 4,000-visit plan `0d15f7ff…`, and square-root loss. It did not load or modify token-mean checkpoint 250 (`11af8df6…`). All 2,986,457 supervised tokens were visited. Mean throughput was 722.8 supervised tokens per second. Worker time was 4,207 seconds.

Token-mean validation loss, which did not select the checkpoint: 3.5886 at step 0, 2.7940 at 50, 2.7234 at 100, 2.6763 at 150, 2.6587 at 200, and 2.6557 at 250. The token-mean run at the same steps was 2.8804, 2.7777, 2.7225, 2.7068, and 2.7042 from step 50 onward.

Executed loss shares were articles 57.7%, continuations 18.4%, openings 14.3%, X 4.8%, and LinkedIn 4.8%. The token-mean shares were 68.6%, 20.2%, 7.6%, 1.1%, and 2.6%.

Host RAM reached a minimum of 206 MiB. Peak GPU use was 11,069 MiB of 16,303 MiB, with at least 5,234 MiB still free. Minimum free disk was 1.52 GiB. Peak commit was 0.846. The Segment-006 stop rules did not fire. A first process exited before step 1 because the fused loss required the divisor as a tensor; that attempt wrote no checkpoint. The completed run used the same tested formula.

## Comparison with token-mean checkpoint 250

The new adapter was generated on the frozen EXP-20261112-001 suite. Base, relabel, and checkpoint 250 outputs were reused. Decoding was unchanged. The later leading-length sentence was not added. Writing quality was not scored: the established calibration failed because the injection check was obeyed. X and LinkedIn are one prompt each.

Copy failures stayed at zero on every distinct prompt.

Article style distance improved by 0.065, interval −0.122 to −0.011. Article perspective did not separate, interval −0.098 to 0.036. Article task adherence rose by 0.278, interval 0.083 to 0.444. Articles were 372 words shorter, interval −593 to −146. Completion fell from 3/6 to 2/6. Early stops rose from 0/6 to 2/6, still below the relabel rate of 0.75. One article still hit the length limit.

Opening style did not separate, interval −0.275 to 0.201. Opening perspective moved away from the author by 0.137, interval 0.009 to 0.297. Opening task adherence fell by 0.111, interval −0.227 to −0.008. Opening completion stayed 5/6.

The single X post was 55 words against 52, with style 0.18 closer and perspective 0.24 farther. The single LinkedIn post fell from 185 words to 41, with style 0.47 farther and perspective 0.50 farther. Task adherence stayed 0.5 on both. Those are one observation each, not a short-form result.

## Decision

Square-root weighting is not preferable to token-mean weighting. The predeclared failure occurred: opening perspective got worse and the interval excludes zero. The article style movement is real on these six titles, and it arrived with shorter articles and more early stops, so it does not show better complete-document writing.

Keep token-mean checkpoint 250 as the comparison adapter. Do not start another fine-tune from this result. If a later run is approved, the one change to test is square-root weights on complete articles and continuations only, with opening visits left on token-mean. Equal example weights would raise the opening share further. Do not add truncation, topic relabeling, or more steps to that test.
