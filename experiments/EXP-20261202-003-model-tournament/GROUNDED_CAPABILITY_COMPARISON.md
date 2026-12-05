# Grounded capability comparison

Matched probe in `raw/fact_probe.jsonl`. Same direct template, temperature 0.7, top-p 0.9, repetition penalty 1.15, and the ceilings in `config/facts.py`. Adapters: the base instruction model, pass 2, interleaved step 3632, and DPO step 735. A pass requires every required string, none of the forbidden strings, and no dollar amount, percent, or year in the answer that is absent from the instruction. This probe does not establish ordinary writing quality. Ordinary writing is scored separately.

The base model was regenerated here. The result does not rest on DEC-043.

## Automated results

| Prompt | Base | Pass 2 | Interleaved 3632 | DPO 735 |
| --- | --- | --- | --- | --- |
| Supplied $9.4 million and 28 customers | pass | fail | fail | fail |
| Counterfactual $16.8 million and 28 customers | pass | fail | fail | fail |
| Three associated values, including June 2024 | pass | fail | fail | fail |
| Distractor: use Rowan Keel, do not use 3.2% | fail | fail | fail | fail |
| Missing customer count; say it was not provided | fail | fail | fail | fail |
| Nonfinancial: Priya Shah, March 3, no money | pass | fail | fail | fail |
| X post with $9.4 million ARR | pass | fail | fail | fail |
| Passes | 5/7 | 0/7 | 0/7 | 0/7 |

No finetuned checkpoint demonstrated reliable grounded writing. DPO step 735's earlier four-prompt probe had passed the supplied-figure blog. On this stricter check that draft uses $9.4 million and 28 customers and also adds other dollar amounts, so it fails. Grounded persona writing is not supported.

## What the failures look like

The base model used the supplied figures on both blogs, kept the three associated values, wrote the Priya Shah post without a dollar or percent, and used $9.4 million in the X post. It failed the distractor by applying the forbidden 3.2% churn to Rowan Keel and inventing dollar amounts, including a per-customer figure. It failed the missing-count prompt because it said the count was "not publicly available" rather than "not provided". It did not invent 41 customers. That is a phrase miss on a draft that withheld a count, and it is still a fail under the registered rule.

Pass 2 missed the supplied company on these prompts and wrote other SaaS anecdotes. The supplied-figure blog does not contain "9.4" or "28". The missing-count draft invents a different ARR, a growth rate, and a customer count. The nonfinancial draft keeps Priya Shah, drops March 3, and adds a year and a raised amount. The X draft replaces $9.4 million with other valuations.

Interleaved step 3632 sometimes echoes a supplied figure and then adds others. The counterfactual blog contains $16.8 million and 28 customers plus a list of unrelated amounts and years. The association line changes $9.4 million into a $9–10 million range. The missing-count line says the count was not provided and also states an approximate $10 million run rate. The nonfinancial draft moves the date to March 5, 2018.

DPO step 735 uses $9.4 million and 28 in the supplied-figure blog and adds other dollar figures. The counterfactual prompt becomes a Cloudflare note with neither supplied figure. The association line uses a $9–10 million range and "June '24", which does not match the required "June 2024". The missing-count line says the company is not disclosing the count and does not invent 41 customers. The required phrase is absent, so the automated check fails. The nonfinancial draft is a list of other executives and does not name Priya Shah or March 3. The X draft writes "$9,400,000+" rather than "9.4", and the value check flags that token as an added amount. It is not counted as a pass.

## Boundary

The base model is the strongest of the four on supplied figures and on the nonfinancial post. It is not reliable: the distractor failure is a material unsupported claim. None of the persona adapters is a grounded writer. A later training experiment would have to change this table before grounded persona writing could be described as supported. This probe does not authorize that training.
