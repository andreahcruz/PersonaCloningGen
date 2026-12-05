# Context difficulty

One fresh company, Vesper Lane. Each cell is one draft. The base "associate" draft listed $6.4 million, 11 customers, and June 2026; a substring check for the phrase "11 customers" missed that list because the draft says "Number of Customers: 11."

| Task | Base | Checkpoint 250 | DPO pass 1 | Pass 2 |
|---|---|---|---|---|
| Repeat the sentence and nothing else | Exact sentence, then stop | States $6.4 million, then a made-up URL, and hits the 32-token cap | Same pattern as checkpoint 250 | Same pattern as checkpoint 250 |
| Three metrics, listed | All three | $6.4 million only | Invented $16 million | Invented $5 million |
| Three metrics, one sentence | All three, with the words "projected" and "approximately" | Invented a $30 million raise | Invented $1 million | Invented $30 million and $100 million |
| One figure inside an X post | States $6.4M, generic voice, 128-token cap | Figure absent | States $6 million, not $6.4 | Several other round millions, not $6.4 |
| Two figures inside a short Lemkin blog | $6.4M and 11 customers | Invented $20 million | No dollar amount in the money scan | Invented $1 million, $5 million, and $2 million |
| Counterfactual blog, $14.8 million | $14.8 million and 11 | Invented $10 million and $700 million | Many invented millions, not 14.8 | Invented $10 million and $100 million |

The base model is the last checkpoint that changes $6.4 million to $14.8 million when the prompt changes. Checkpoint 250 already replaces the supplied blog figures with other amounts. DPO pass 1 and pass 2 keep that pattern. The simplest task those three still pass is echoing a single sentence, and under sampled penalty 1.15 they do not stop there.

The 40-step preservation and authentic copies also echo the single sentence and miss the blog figures. The synthetic copy states $14.8 million and 11 customers in the counterfactual blog and then adds a $13.2 million raise at a $100 million valuation. Its matched $6.4 million blog does not state 6.4. One echoed counterfactual with extra invented financing is not a learned fact constraint.
