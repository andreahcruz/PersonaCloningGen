# Statement-level audit

The document-level audits in `EXP-20261123-002` and `EXP-20261123-005` are unchanged. This pass scores each saved statement on its own. A statement is not rejected because its document failed, and it is not accepted because a number string occurs in the source.

456 saved candidates were labeled. The first pass marked a statement incorrect when a number was missing, split, or newly introduced, when a question became an assertion, or when a negation in the evidence disappeared. A near-copy of the author's sentence, or a sentence with first person, second person, or an exclamation mark, was marked stylistically contaminated. The remaining 100 statements were read against their source span or passage.

| Method | Candidates | Neutral | Styled | Incorrect | Uncertain | Neutral rate |
|---|---:|---:|---:|---:|---:|---:|
| Llama attempt 1 | 86 | 2 | 0 | 71 | 13 | 0.02 |
| Llama attempt 2 | 63 | 3 | 0 | 43 | 17 | 0.05 |
| Llama attempt 3 | 86 | 4 | 0 | 71 | 11 | 0.05 |
| Source-grounded Llama | 49 | 7 | 27 | 8 | 7 | 0.14 |
| Span-copying pipeline | 64 | 0 | 63 | 0 | 1 | 0.00 |
| Qwen config A | 54 | 1 | 18 | 1 | 34 | 0.02 |
| Qwen config B | 54 | 12 | 17 | 13 | 12 | 0.22 |

Twenty-nine statements were marked neutral, and 26 of those strings are unique. They come from the same eight frozen documents. Examples that were kept include Shalin Jain's HappyFox headcount and ARR, the Mutiny event on July 13, the customer-count line of 593, and the Five9 sale price. Examples that were not kept include "13 sources" for 13 opportunities, "Logos" for "New logos", and the $550,000,000 heading turned into a claim that five learnings exist at that revenue.

The neutral labels are this reader's labels. They are not a second reader's audit, and they are not training labels until that audit exists. Styled, incorrect, and uncertain statements are not trusted labels.
