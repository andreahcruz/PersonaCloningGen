# Regression results

Prompt version `social-label-v4`, SHA-256 `00266a498952bf7541649f1f6d3292efe00eec77225ff3afeb6b7e00be73797f`. Model `qwen2.5:32b`, temperature 0. The prompt was edited once on this development set, before the fresh sample existed. Mechanical gates were then reapplied to those same model outputs. The fresh sample was not used to change the prompt or the gates.

The model is called only when `topic_eligible` is true. The instruction, when one is stored, is topic-only:

`Write a complete {X post|LinkedIn post} in the style of Jason Lemkin about: {topic}.`

Angles are not stored. A topic under three words, a topic on the vague-slogan list, a percent sign, or a figure attached to a result word is dropped. A funding threshold such as `$2M` can remain when it is the setting rather than the punch line. Author text is not modified.

File: `REGRESSION_LABELS.jsonl`, SHA-256 `e1b31e231e8e3a5899b45971bc96f5fb97c845f900dc3d6143d13ce90f258b61`.

| Post | Class | Result |
| --- | --- | --- |
| `linkedin-017` | original argument | Topic kept: "founder duties after $2M funding." This does not tell the model to delegate the CMO, CCO, or CRO. It also does not name the keep-versus-hand-off distinction. No reversal, incomplete specificity. |
| `linkedin-025` | job ad | No model call. Rejected as a job advertisement. |
| `linkedin-061` | promotion | No model call. Rejected as a signup. |
| `x-004` | link pointer | No model call. |
| `x-001` | ambiguous quotation | No model call. |
| `x-010` | short observation | Topic kept: "toxic employee impact." The doubling sequence is not in the topic. |
| `x-050` | short observation | Topic kept: "email response time." The 72-hour line is not in the topic. |
| `x-075` | short observation | Model abstained and returned no topic. The Mailchimp scale post is still unlabeled. |
| `x-080` | short observation | Model abstained and returned no topic. The overload-or-bored post is still unlabeled. |
| `x-091` | short observation | Model returned "Easy Tech." The three-word floor rejected it as too thin. |
| `fresh-x-015` | short observation | Topic kept: "co-founder worries and ideas." The unnamed "it" is not invented. |

The known promotion, job-ad, link, and quotation failures are closed on this set by the classifier, not by a special case for those ids. Two meaningful short posts are still abstained. That residual was left in place so the fresh sample could measure it.
