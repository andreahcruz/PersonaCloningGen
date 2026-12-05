# New social labels

6,152 eligible posts had no journal row: 6,148 X short observations and 4 LinkedIn questions. They are being labeled with `social-label-v4` on `qwen2.5:14b`, then one check from the EXP-20261115-007 verifier, and at most one repair. The prompt text is unchanged. The generation cap is 160 tokens, which is enough for the JSON topic and is the only efficiency change.

A topic is accepted only when the checker accepts it. Vague slogans, flipped comparisons, and punch-line topics are rejected or left unresolved by that checker. Unresolved rows are not given a substitute topic. Progress is `raw/new_social_labels.jsonl`, one source id per line, and a rerun skips ids already written.

The run is resumable. It does not relabel the 1,654 journal rows.

The file now has 6,152 rows: 1,144 accepted as generated, 281 accepted after one correction, 623 rejected, and 4,104 unresolved. One local-model server error stopped the first pass at 2,231 rows. The rerun kept those rows and finished the rest. 1,319 accepted posts were new relative to the checkpoint-250 visits and entered the training file.
