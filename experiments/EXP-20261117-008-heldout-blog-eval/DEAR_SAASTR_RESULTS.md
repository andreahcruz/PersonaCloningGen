# Dear SaaStr results

Forty family-disjoint Dear SaaStr titles. The same prompt and seed were used for both adapters. Lower style and perspective distances are closer to the 343 held-out Dear SaaStr articles that were not in this sample.

| | Checkpoint 250 | All-blog |
| --- | ---: | ---: |
| End of sequence | 38/40 | 39/40 |
| Sentence-final | 23/40 | 20/40 |
| Opens with "Dear SaaStr" | 40/40 | 34/40 |
| Mean words | 550 | 469 |
| Mean tokens | 722 | 617 |
| Full-draft style | 0.745 | 0.725 |
| First 200 words style | 0.873 | 0.828 |
| Perspective distance | 0.586 | 0.532 |
| Drafts with a citation artifact | 6/40 | 6/40 |
| Drafts sharing an 8-word span with the source article | 12/40 | 1/40 |

Paired difference, all-blog minus checkpoint 250. A negative style or perspective difference means the all-blog draft is closer to the held-out reference.

| Measure | Mean difference | 95% interval | p |
| --- | ---: | --- | ---: |
| Full-draft style | −0.019 | [−0.124, 0.083] | 0.71 |
| First 200 words | −0.047 | [−0.153, 0.046] | 0.38 |
| Perspective | −0.053 | [−0.135, 0.031] | 0.22 |
| Words | −81 | [−204, 46] | 0.22 |
| Sentence-final | −0.075 | [−0.300, 0.150] | 0.67 |
| Source 8-word copies | −1.075 | [−1.875, −0.425] | 0.0017 |

The style intervals include zero. The median full-draft style difference is +0.010, so the small negative mean is not a consistent shift. Checkpoint 250 repeats an 8-word span of the prompted article more often. Those spans were not supplied in the prompt. The all-blog adapter also misses the Dear SaaStr opening on 6 of 40 questions.

On the pre-specified title "When Is It Too Soon to Target Enterprise Customers in SaaS?", both drafts answer in the Dear SaaStr frame and stop on their own. Checkpoint 250 is 278 words and includes a citation artifact. The all-blog draft is 635 words and does not.
