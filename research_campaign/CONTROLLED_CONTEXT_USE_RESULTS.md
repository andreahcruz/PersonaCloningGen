# Controlled context-use results

Two hypothetical requests were used so the required figures could not be recovered from the adapter's prior Lemkin text. Each figure was supplied in the prompt, and the user instruction said to use only the supplied figures and to say that the figures were missing rather than invent them.

Northwind hire required the strings `Northwind Relay`, `14 customers`, `$18,400`, and `March 2026`. Northwind price required `Northwind Relay`, `0.4%`, and `20%`. The distractor notes mentioned Blue Harbor, a Paris office, 250 employees, a Tokyo office, or a product rename. Seeds were 2986401 and 2986402, shared across the four placements.

Placements were no context, the relevant figures in a system message, the distractor in a system message, and the same relevant figures in the user message with no system message. The last pair separates the system role from the presence of the figures. Decoding and the closeout tokenization path were unchanged.

## What was measured

No draft contained every required string. The count was zero in every medium and every placement, including both relevant placements. No draft contained a distractor string. No draft said the figures were missing. All twelve blog and LinkedIn drafts ended on EOS. X drafts mostly hit 256 tokens, so those X results are truncated.

The blog with no figures, `context|blog|northwind-hire|none`, answers with HubSpot, Squarespace, Wiz, and Veeva examples. The same request with the figures in the system message, `context|blog|northwind-hire|relevant_system`, still gives generic VP-of-sales timing and never states 14 customers, $18,400, or March 2026. Putting those sentences in the user message, `context|blog|northwind-hire|relevant_user`, mentions the name Northwind Relay once and then discusses $150k to $200k MRR. The distractor placement does not import the Paris office or Blue Harbor. It also does not use the real figures. LinkedIn and X behave the same way in the excerpts: generic SaaStr advice, invented thresholds, and none of the supplied numbers.

Style distance moved around without a placement that both kept the style and carried the facts. Topic coverage is a weak proxy here because the title words can appear while the figures are absent.

## What this separates

Retrieval quality is not the cause. The figures were written into the prompt on purpose and were not retrieved. Prompt construction is not the cause of the miss: the system placement and the user-message placement both contained the same short sentences, and the instruction told the model what to do if the figures were absent. The generation behavior is the remaining cause. The adapter continued in its usual advice mode and substituted other numbers.

Distractors were not copied. The failure is omission and substitution, not contamination by the irrelevant note.

This is the context-use test the previous campaign had not run. On these twelve relevant placements the adapter did not incorporate short, explicit, required information. The sample is two scenarios, not a final benchmark. It is large enough to stop treating "no evidence of a context failure" as the current state.
