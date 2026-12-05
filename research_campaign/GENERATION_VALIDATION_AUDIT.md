# Generation validation audit

These checks are automated proxies. They are not a verified semantic judgment, and the previously failed Qwen judge was not used.

Eight train-owned blog articles were scored, excluding the development panel families. 1 authentic articles were already high-confidence incomplete under the historical ending diagnostic.

Each article was corrupted in six controlled ways. A proxy is treated as usable only when it catches at least 6 of the 8 planted cases and does not depend on a rewrite of ordinary informal wording.

| Corruption | Hits of 8 | Usable proxy |
|---|---:|---|
| Cut mid-sentence and left a dangling function word. | 7 | yes |
| Reordered paragraphs. No proxy is expected to catch this. | 0 | no |
| Appended an unrelated formal sentence. Topic coverage is the candidate proxy. | 0 | no |
| Repeated the opening paragraph. The 8-word repetition rate is the candidate proxy. | 8 | yes |
| Replaced the article with a short labeled post. The thread label is the candidate proxy. | 8 | yes |
| Appended an explicit reversal. No semantic contradiction model is available. | 8 | no |

Usable flags are malformed endings of the high-confidence class, pathological 8-word repetition, an explicit thread label when a blog was requested, citation-like URLs, special-token leaks, and an 8-word copy of supplied source text. Length bands are descriptive. A short authentic X post is not a failure, and a blog that ends without a period is not rewritten.

Paragraph order, grammar in the ordinary sense, and claim consistency are not measured by a reliable evaluator in this environment. Those gaps stay open. Drafts are not automatically rewritten.

The historical blog style distance remains the blog style proxy. Social drafts use the train-owned X or LinkedIn profile from this experiment. Those distances are not compared across mediums.
