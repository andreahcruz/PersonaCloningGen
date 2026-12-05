# Social semantic topic audit

This is one reading of the 52 saved confirmation and extra-seed X and LinkedIn drafts from pass 2 and DPO step 735. The drafts were shuffled and coded before the model key was opened. The codes are in `metrics/semantic_labels.json`. The joined table is `SOCIAL_JOINT_SUCCESS_METRICS.csv`.

The reading is not a model judge and not the lexical topic metric. Lexical overlap and this reading disagreed on 17 of the 52 drafts.

## Rubric

- **Direct.** The draft addresses the requested subject and the requested angle.
- **Partial.** The draft is on the subject and misses part of the angle, or the on-topic part is only the opening of a different essay.
- **Neighboring.** A related SaaS topic replaces the requested angle.
- **Unrelated.** The draft is substantially off the request.
- **Ambiguous.** The draft does not contain enough of an answer to judge.

A thin but on-angle sentence is direct. Substance, medium, and completion are recorded separately.

## Counts

| Set | n | Direct | Partial | Neighboring | Unrelated | Ambiguous | Finished | Inside the platform limit | Lexical hit | Joint, direct | Joint, direct or partial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DPO 735 confirmation, X | 10 | 4 | 3 | 3 | 0 | 0 | 10 | 10 | 5 | 4 | 7 |
| DPO 735 confirmation, LinkedIn | 10 | 8 | 0 | 1 | 0 | 1 | 7 | 9 | 8 | 6 | 6 |
| DPO 735 extra seed, X | 3 | 2 | 0 | 1 | 0 | 0 | 3 | 3 | 1 | 2 | 2 |
| DPO 735 extra seed, LinkedIn | 3 | 1 | 1 | 1 | 0 | 0 | 2 | 3 | 3 | 0 | 1 |
| Pass 2 confirmation, X | 10 | 6 | 3 | 1 | 0 | 0 | 1 | 1 | 7 | 0 | 1 |
| Pass 2 confirmation, LinkedIn | 10 | 5 | 4 | 1 | 0 | 0 | 5 | 6 | 7 | 4 | 5 |
| Pass 2 extra seed, X | 3 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 2 | 0 | 0 |
| Pass 2 extra seed, LinkedIn | 3 | 0 | 2 | 1 | 0 | 0 | 2 | 3 | 2 | 0 | 1 |
| All 52 | 52 | 26 | 14 | 10 | 1 | 1 | 30 | 35 | 35 | 16 | 23 |

Joint, direct means the draft is finished under completion-assessment.v2, inside the platform character limit, and coded direct. Joint, direct or partial uses the same completion and platform gates and accepts a partial. Those three gates are not substitutes for one another.

On the proposed social route, confirmation only:

- X: 4 of 10 are finished, inside 280 characters, and direct. 7 of 10 meet the inclusive joint gate. All 10 finished and all 10 were inside 280. The lexical score was 5 of 10.
- LinkedIn: 6 of 10 meet both joint gates. 7 finished, 9 were inside 3,000 characters, and 8 were direct. One direct draft was not finished, so it is not a joint success. The lexical score was 8 of 10.

Pass 2 often addresses the X subject and still fails the joint gate because the post is longer than 280 characters. Confirmation X was direct on 6 of 10 and inside the limit on 1 of 10. Topic adherence does not repair that length failure.

## What the misses are

The proposed writer's confirmation misses are angle substitutions and one stub, not a single missing keyword.

- Hiring is a frequent topic. One X draft answered "when to hire the first account executive" with the title "10 Mis-Hires That Can Kill Your Startup." The lexical check counted a hit. The draft does not answer the question.
- "What changes when the buyer is a large company instead of a founder" was answered, by both adapters, with selling or buying the company. One DPO X draft says only: "When you buy a startup, it's not just a product. It's a team." One pass 2 X draft is about selling the startup to Facebook, Google, Microsoft, or Amazon. One pass 2 extra-seed draft is a SaaStr session plug about M&A.
- Product-market fit was answered with an Algolia growth anecdote and, on another seed, with a recruiting observation. Neither says how a founder can tell.
- The board-metrics request produced a post about how to run a board meeting. It names no monthly metric list. The lexical check still counted a hit.
- One efficiency LinkedIn draft names a related question and stops: "When Growth Gets Too Expensive, What Do You Do? And also …"

A direct contrast is the short X post: "When you sell to another startup, it often has to be 'good enough.' But if they are big and have scale already... there's no excuse not to make it great." That one does address the buyer. It had no lexical hit. The lexical metric both misses direct drafts and credits neighboring ones.

## Representative drafts

Direct and thin. Request: how to raise prices without losing the customers who already bought. "One subtle but important tip on price increases: You have to give your existing customers a heads up." The angle is present. The post is one sentence.

Direct and substantive. Request: what a VP of Sales has to own in the first two quarters. "By Q2, you need: a true sales process, better hiring, more leads, and stronger pipeline growth."

Neighboring. Request: what changes when the buyer is a large company. The draft discusses an acquisition, the acquisition team, and deal value per employee. That is a different transaction.

Unrelated promotion. Request: the same buyer question. The draft promotes a SaaStr conversation with Lenny San and Salesloft about why VCs sell too early. The requested comparison is not in the post.

Partial, then a different essay. Request: how to raise prices without losing current customers. The opening tells the reader not to raise every bill 20 percent overnight and to keep the largest accounts. The rest becomes a SaaStr tarnish and fund essay.

## Style, perspective, and promotion

Most direct short posts are stylistically plausible: contractions, an ARR threshold, and a blunt claim. The long padded posts, including the general VP-of-Sales list and the market-size essay, are not plausible as finished X posts even when some of the subject is present.

This reading did not check each claim against a source document. A Lemkin-like ARR threshold is not author evidence. Specific company anecdotes and dollar figures were added without a supplied source. That is the same grounded-writing limit already measured, not a new factual score.

Seven of the 52 drafts were marked as using a SaaStr event, sponsor, or product update as a substantial part of the answer. DPO confirmation X had none of those seven. Promotion is a real secondary habit. It is not the main confirmation failure on the proposed X route.

## What this says about the existing supervision

The curriculum has 1,318 topic-conditioned X rows and 200 topic-conditioned LinkedIn rows, against 7,012 unanchored X persona rows and 214 unanchored LinkedIn persona rows. Forty-seven AI-capped posts still have their ordinary persona rows. Those counts are from the earlier coverage audit. This reading does not reopen that inventory.

The observed failures do not line up with one cause:

- Missing coverage is not a sufficient explanation. The hiring miss is on a frequent topic. The buyer-versus-founder miss is an angle collision that appears on more than one seed and on both adapters.
- The instructions were already specific. They named the first account executive, the first two quarters, the first year of logo churn, and a large-company buyer rather than a founder. The drafts still substituted a neighboring Lemkin subject.
- Narrow lexical labels are a real measurement problem. They are not, by themselves, evidence that the training labels are wrong.
- This reading cannot show that the training labels are inaccurate. It did not relabel the 1,318 rows.
- The generator prefers a familiar neighboring essay, a title, or a stub. That is weak preference supervision for the asked angle.
- Promotional habit explains some drafts and does not explain the hiring title or the product-market-fit anecdote.
- Instruction following is still weak on stubs and on the enterprise-buyer versus acquisition distinction.

More labeling is not supported just because many posts are unlabeled, and the current labels are not shown to be sufficient just because misses occur on both frequent and uncommon topics. The frequent hiring miss is the evidence against that shortcut.

The supported next experiment, not run here, is one topic-adherence preference update. Chosen and rejected answers should be close in length, so the X length gain at step 735 is not traded away. Rejected answers should be the observed substitutions: a neighboring angle, a title with no answer, and an unrelated SaaStr promotion. A new labeling sweep is a different project and is not justified by these 52 drafts. A longer prompt was not tested. The prompts that failed were already specific, so prompt wording is not the intervention these failures select.
