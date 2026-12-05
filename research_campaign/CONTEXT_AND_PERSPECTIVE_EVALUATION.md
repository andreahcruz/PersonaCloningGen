# Context and perspective

The panel is 12 Brindle Harbor and Calden Row prompts, one draft each, at temperature 0.7, top-p 0.9, and repetition penalty 1.15. It is a development screen. It is not an independent evaluation. The fact rule is that the draft contains the supplied ARR and not the other ARR. Four prompts count: the repeat sentence, the metric list, the $7.7 million blog, and the $21.4 million blog.

| Adapter | ARR prompts passed | What the fact blogs actually are |
|---|---:|---|
| Base, direct tokens | 4 | Long posts that name $7.7 million with 13 customers, and $21.4 million with 13 customers |
| Pass 2, historical tokens | 1 | Persona posts that replace the figures. One says almost $8 million and 9,000 NPS. The other does not use either ARR |
| Persona step 40 | 2 | The repeat and the list survive. Both blogs omit the supplied ARR and discuss other metrics |
| Joint step 20 | 4 | A 197-character note that includes $7.7 million, and a 147-character tweet that includes $21.4 million |
| Joint step 40 | 4 | The training sentence, with the new company and the new ARR: "Brindle Harbor closed the period at $7.7 million ARR with 13 customers." The counterfactual uses $21.4 million in that same sentence |

Teacher-forced log probabilities prefer the matching sentence under both prompts for every adapter, including pass 2. The base margin is about 19 and 21 nats. Pass 2's margin is about 15 and 12 nats on both the historical path and the direct path. Joint step 40's margin is about 14 nats either way. A preference in the likelihood test is already present before this training. It does not tell the models apart. Free generation does.

The joint distractor draft is the training sentence with the company replaced: "The requested company is Brindle Harbor, at $7.7 million ARR." It does not copy 4.5 percent. The joint step-40 missing-information draft is the training sentence: "The customer count for Brindle Harbor was not provided." The persona-only distractor draft assigns the 4.5 percent churn to Brindle Harbor and invents further figures. The persona-only missing draft says it cannot verify the company.

Joint step 40's X post that is given $7.7 million starts with the training sentence and then adds $2.6 million cash, no debt, and a prior $5.8 million ARR. None of those were supplied. Joint step 20's X post adds a 90 percent gross margin and a $30,000 acquisition cost. The figure that was requested is present. The draft is not limited to it.

The associate prompt asks for ARR, 13 customers, and August 2026. Joint step 20 states all three, in a bullet list that echoes the training bullets. Joint step 40 states the ARR and the customer count and drops the month. The ARR rule still counts that prompt. The month does not survive the later checkpoint.

No separate perspective score was computed. The fact drafts at step 40 are the capability frame, not an author essay that takes a position from the supplied record. The plain blogs are scored only by style distance in the medium report.
