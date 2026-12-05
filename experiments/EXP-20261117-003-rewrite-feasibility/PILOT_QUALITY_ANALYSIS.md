# Twenty-passage pilot

The 20 sources were frozen in `config/pilot_ids.json` before generation. They are passages already rewritten in EXP-20261117-002, chosen because that run had an entity false positive, a generic connective, a long copy, a number problem, or a weak style change. This is a development sample, not a new validation set. `qwen2.5:14b` wrote one draft each at temperature 0.4, then one correction when the frozen checker found a hard failure, an added connective, or a long copy. Thirteen passages took that correction.

| | Old rewrite of these 20 | New rewrite |
| --- | ---: | ---: |
| Content-ok | 2 | 1 |
| Warning | 9 | 13 |
| Hard fail | 9 | 6 |
| Mean shared word run | 11.0 | 7.9 |
| Shared run above 10 | 5 | 2 |
| “However” added |  | 9 |
| “Additionally” added |  | 2 |
| Sentence-initial “It is” |  | 1 |

By format the new labels are blog 0 content-ok, 7 warnings, 2 hard fails; LinkedIn 0, 2, 4; X 1, 4, 0.

What improved on individual passages:

- `blog-009` was a 19-word copy and is now a 7-word overlap, with `80%` still present. The voice is flat: “I cannot express the frequency with which I encounter startups.”
- `blog-027` no longer fails the `100x` check. It does start a sentence with “It is.”
- `blog-031` no longer fails the dollar and percent checks. It still inserts “However,” and it writes `$27B` as “$27 billion.”

What did not improve:

- `blog-005` still shares 35 words and still adds “However.” The correction was asked to remove both.
- `blog-007` still adds “However” and “Additionally.” It also expands FDE to “Feature Development Engineer,” which the source does not say. The checker does not catch a wrong expansion when the acronym is still present.
- `linkedin-036` still fails on currency, percent, a scaled count, and a name.
- `x-019` was content-ok before and is content-ok again. One clean pair in a set of 20 is not a pipeline.

Em dashes fall from 6 passages to 2. Ellipses fall from 8 to 1. Those are author habits leaving the text, in the same direction as the first 150 rewrites.

The second local model, `llama3.2`, rewrote four of the same passages with the same instructions and no correction. `blog-007` again contains “However.” `blog-009` drops names and changes a scaled figure. `linkedin-002` trips the negation check. `x-019` grows from a short post to 97 words and fails the length rule. A second rewriter does not remove the fingerprint, and it adds its own content misses.
