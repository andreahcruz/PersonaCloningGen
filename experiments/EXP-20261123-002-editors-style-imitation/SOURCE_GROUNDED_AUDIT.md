# Source-grounded audit

Rules below were fixed before the recovered statements were generated. The sample is the existing frozen id list in `metrics/audit_sample.json`. The extraction unit is the first 700 words of each train document.

## Automatic acceptance

A document passes the automatic gate only when it has 4 to 8 statements and every statement has an exact source span inside that 700-word unit. A selected statement does not have to cover the whole article. Anything it asserts has to pass the checks below.

- Digits: every digit group in the statement, with commas removed, occurs in the span.
- Speaker: a statement that names Jason Lemkin is rejected when the span contains neither “Lemkin” nor “Jason”.
- Guest: a statement that names Lemkin and whose span names Shalin Jain or HappyFox is rejected. Omitting Lemkin is allowed.
- Entities: a capitalized name or acronym in the statement must occur in the span. “The writer” and “The source” are allowed only when the span contains first person (`I`, `my`, or `we`), and they do not license the name Jason Lemkin.
- Negation: if the span contains `not`, `never`, `no`, or `n't`, the statement must contain one of those. If the statement contains one and the span does not, the statement is rejected.
- Cause: if the span contains `because`, `therefore`, `caused`, or `led to`, the statement must contain one of those.
- Style: the statement is one sentence, at most 45 words, and does not keep `folks`, `gonna`, `wanna`, or an exclamation mark.

The ledger records one row per candidate with `accepted` or the rejection cause. These checks are not a human reading. After the automatic gate, the statements are read against their spans. A document is accepted only when that reading also keeps the span’s proposition, attribution, and quantities.

If any of the eight documents falls short of 4 accepted statements, the sample fails. The gate is not relaxed, and the corpus is not scaled.

## Results

The recovered run is `raw/source_grounded_audit.jsonl`. The item ledger is `metrics/rejection_ledger.jsonl`. Automatic counts were 8, 3, 4, 6, 7, 6, 8, and 7. `blog:1389` has 3 accepted statements, so the automatic gate fails. Forty-nine candidates were marked accepted and seventeen were rejected. Rejections were dropped or added negation, or a capitalized token that was not in the span.

The automatic flags are not the reading. These accepted statements change the span:

- `blog:1800` turns “maybe even in a low-margin B2C world” into an assertion that 10x makes sense there.
- `blog:2215` reduces the cold-outreach advice to “can be effective,” and turns a quoted “we’ve raised $5m already” into “We have already raised $5 million.”
- `blog:2657` turns “Sign up for FREE here: What is The Second Lever?” into “The Second Lever is a free resource.”
- `blog:3036` turns the heading “5 Interesting Learnings at $550,000,000 in ARR” into a claim that the company achieved that ARR with 5 key learnings, and changes “New logos” to “Logos.”
- `blog:3441` reads the link title “The Power and Honesty in a L4M Model” as a concept discussed in the model, and turns “we have to plan September 2021” into “CEOs and founders plan September 2021.”
- `blog:656` answers “100 users or 100,000?” as a requirement to handle either, and attaches “they already have” to the writer’s founding experience.

`blog:1` keeps Shalin Jain on the HappyFox quantities. That does not carry the other seven documents. The sample fails the reading. It was not scaled, and it is not a diagnostic-training set. Some negation flags also came from a curly apostrophe the checker did not treat as `n't`. Those flags are not why the sample fails.
