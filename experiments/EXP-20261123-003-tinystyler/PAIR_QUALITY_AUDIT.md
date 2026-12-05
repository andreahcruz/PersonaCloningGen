# Pair quality audit

Rules below were fixed before the paraphrases were generated. Passing JSON or a shorter wording is not acceptance. An embedding similarity score is not used.

A pair passes the automatic gate only when all of the following hold:

- The source span is at most 60 PEGASUS tokens and comes from the frozen train id.
- Every digit group in the paraphrase, with commas removed, occurs in the span.
- A paraphrase that names Jason Lemkin is rejected when the span contains neither “Lemkin” nor “Jason”.
- A capitalized name or acronym in the paraphrase occurs in the span. “The writer” is allowed only when the span has first person, and it does not license the name Jason Lemkin.
- Negation markers move together: `n't`, `not`, `never`, and `no`.
- If the span contains `because`, `therefore`, `caused`, or `led to`, the paraphrase keeps one of those.
- The paraphrase has at least 8 words and at least 40 percent of the span’s word count. A shorter output is treated as a summary, not as a style-neutral rewrite.

The automatic gate is not a reading. A pair is accepted only when the reading also keeps the span’s proposition, attribution, quantities, and qualifications. If any of the eight pairs fails, the sample fails and reconstruction training does not start.

## Results

Eight paraphrases were generated. The ledger is `metrics/pair_ledger.json`.

| Id | Automatic result |
|---|---|
| blog:1087 | pass |
| blog:1492 | summary length; “September” is not in the span |
| blog:1880 | summary length |
| blog:2292 | negation dropped |
| blog:2710 | summary length |
| blog:3092 | pass |
| blog:362 | summary length |
| blog:682 | summary length |

Two of eight pass the automatic gate. The reading rejects both. `blog:1087` drops the span’s figures, 48% of pipeline and 33% from sales. `blog:3092` drops the $9 million raise and makes “sell everything” the cause of the deal. `blog:1880` says nCino is a big player if you are not in the space; the span says the opposite. `blog:362` is cut off at “replaced them with an” and the paraphrase ends “with someone else.”

Valid pairs: 0. Rejected pairs: 8. Attribution errors: the nCino reversal and the invented “someone else.” Unsupported added token: September. Meaning changes: the quantitative drops, the causal rewrite, and the reversal. Style-contrast failures: not scored, because no pair preserved the source. Incomplete outputs: six summary-length paraphrases plus the cut-off span.

The sample fails. Reconstruction training was not started.

