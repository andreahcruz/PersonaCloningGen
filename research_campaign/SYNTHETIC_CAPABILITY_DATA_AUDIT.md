# Synthetic capability data

The synthetic slice is local and deterministic. No second model wrote the targets. The system line says the answer is not Jason Lemkin's writing. Training names exclude Vesper Lane, Ashwick Forge, Pellucid, Redcedar, Northwind, Brindle Harbor, Calden Row, and Kestrel. The evaluation panel uses Brindle Harbor and Calden Row, which do not appear in this file.

| Kind | Rows | Target pattern |
|---|---:|---|
| Counterfactual | 144 | 24 companies, two ARR values, three frames |
| Distractor | 24 | Name only the requested company and its ARR |
| Missing information | 24 | Say the customer count was not provided |
| Extraction | 24 | Return one of five office cities |

All 144 counterfactual targets are unique strings. Stripping the company name leaves three frames: a one-sentence close, a three-line bullet record, and a dated sentence. There are 72 company-and-frame pairs, and each pair has a low and a high ARR. Changing the supplied ARR changes the required target. Customer counts and months also change with the company, so a pair is not a single number pasted into one frozen sentence, but the response frame still repeats.

This is a larger and checked set than the six-sentence file from the previous experiment. It is not several thousand examples, and it is not a varied writing curriculum. It can teach a short answer to follow a supplied integer. It cannot by itself teach a blog to do the same. The realization rows are the long-form context supervision. No external instruction corpus was added. Numerical equivalence, length constraints, and multi-document summarization are not in this file.

The builder rejects a row if a required string is absent from the target, and it rejects a synthetic target that contains a reserved evaluation name.
