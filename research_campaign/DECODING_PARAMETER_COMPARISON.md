# Decoding comparison

Twelve diagnostic development titles, one frozen seed each, output ceiling 4,096, multitask DPO pass 2. Config A is the existing call: temperature 0.7, top-p 0.9, repetition penalty 1.15. The other four change one of those values. Top-p stays 0.9. No top-k, beam, or minimum-length search was run. This subset was chosen for difficult cases, so the means are not an unbiased quality estimate.

Repetition is the share of repeated 8-word spans. Lower style and perspective are closer to the author profile.

| Config | Temperature | Penalty | Full style | Perspective | Topic | Repetition | Words | EOS | Cap | Incomplete | Citations | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.7 | 1.15 | 0.538 | 0.478 | 0.790 | 0.0004 | 1,190 | 11 | 1 | 3 | 2 | 99.0 |
| B | 0.5 | 1.15 | 0.673 | 0.583 | 0.804 | 0.0010 | 1,371 | 11 | 1 | 1 | 0 | 118.7 |
| C | 0.9 | 1.15 | 0.524 | 0.355 | 0.791 | 0.0000 | 977 | 11 | 1 | 1 | 2 | 80.9 |
| D | 0.7 | 1.05 | 0.847 | 0.707 | 0.864 | 0.0328 | 980 | 11 | 1 | 1 | 0 | 85.1 |
| E | 0.7 | 1.00 | 1.432 | 0.687 | 0.764 | 0.3562 | 1,725 | 7 | 5 | 1 | 1 | 156.2 |

## What the changes did

Lowering temperature to 0.5 moved style and perspective farther from the author. One previously short title ran to the 4,096 cap.

Raising temperature to 0.9 moved the diagnostic means closer: style 0.538 to 0.524, perspective 0.478 to 0.355, incomplete endings 3 to 1. The style gap is smaller than the seed-to-seed full-article style gaps of about 0.08 on the independent panel. This one-seed diagnostic slice does not establish that 0.9 is a practical improvement.

Lowering the repetition penalty was harmful. At 1.05, style moved to 0.847 and repeated 8-word spans rose to 0.033. At 1.00, style moved to 1.432, repeated spans rose to 0.356, and 5 of 12 drafts hit the cap. That 0.356 rate is a generation loop. The control's 0.0004 rate is ordinary wording, not a loop.

No combined temperature and penalty configuration was authorized. The penalty changes were not useful.

## Second seed of the retained control

The same four predefined titles were generated again at seed plus 100003. No alternate decoding config was selected, so this is a second seed of the control rather than a bake-off.

| Title | First seed | Second seed |
|---|---|---|
| development:06 | EOS, 473 tokens, style 0.562, perspective 0.424 | EOS, 961 tokens, style 0.517, perspective 0.493 |
| development:08 | EOS, 3,209 tokens, style 0.510, perspective 0.241 | cap, 4,096 tokens, style 0.633, perspective 0.404 |
| development:11 | EOS, 1,555 tokens, style 0.544, perspective 0.336 | EOS, 1,677 tokens, style 0.563, perspective 0.316 |
| development:22 | EOS, 662 tokens, style 0.549, perspective 0.998, incomplete | EOS, 621 tokens, style 0.711, perspective 0.460 |

Absolute style gaps on these four titles are 0.045, 0.123, 0.019, and 0.162. The temperature-0.9 mean style movement of 0.015 is smaller than this seed movement. The second seed also changed whether development:08 finished inside the ceiling.

## Retained settings

Temperature 0.7, top-p 0.9, repetition penalty 1.15. The historical decoding contract stays in place.
