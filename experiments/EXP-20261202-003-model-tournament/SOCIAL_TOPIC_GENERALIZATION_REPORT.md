# Social topic generalization

This report uses the existing coverage audit and the tournament generations. No new labeling run was started. The 47 posts whose AI topic rows were removed remain persona rows.

## What the labels already cover

Eligible sources after frozen groups, the holdout, and the word floors: 8,345 X and 446 LinkedIn. The curriculum has 8,356 X sources and 446 LinkedIn sources. Every topic row sits on a source that also has a persona row. X topic rows: 1,318. LinkedIn topic rows: 200. Unanchored persona rows: 7,038 X in the curriculum arithmetic, and 246 LinkedIn persona-only rows. The 11 extra X curriculum sources are joint-sample rows reused after the newer word floor. They are context-free persona supervision.

The 47 AI-cap removals are 15 X and 32 LinkedIn. That split is reconstructed from the residuals. The build log stored the total. Persona copies remain, so those posts are still trained as context-free style examples. The labeler is lexical: longest taxonomy anchor, rival exclusion within three characters, promo rejection, no embeddings.

Accepted topic rows:

| Topic | X | LinkedIn | Tournament frequency label |
| --- | ---: | ---: | --- |
| AI adoption | 354 | 73 | frequent |
| Sales leadership | 264 | 35 | frequent |
| Startup hiring | 136 | 16 | frequent |
| Startup fundraising | 78 | 14 | moderate |
| Customer success | 55 | 9 | moderate |
| Customer retention | 49 | 10 | moderate |
| Customer churn | 29 | 1 | thin |
| SaaS pricing | 22 | 4 | thin |
| Growth efficiency | 19 | 4 | thin |
| Product-market fit | 11 | 1 | thin |
| Founder-led sales | 4 | 1 | thin |
| SaaS metrics, scaling, enterprise sales | none as these anchors | none | outside the narrow taxonomy |

The full anchor table, including investors, boards, competition, outbound, and multi-product, is in `experiments/EXP-20261202-001-writing-convergence/audit/SOCIAL_TOPIC_COVERAGE_AUDIT.md`.

## What failed, and why

For every confirmed model except DPO step 735, the main X failure is length. Pass 2 finished 1 of 10 confirmation posts and 0 of 3 extra-seed posts, with the rest over 280 characters. Epoch 2 step 1816 finished 0 of 10 confirmation posts, all over 280, and 2 of 3 extra-seed posts. Interleaved step 3632 finished 4 of 10, with 4 over the limit. Those drafts often still contain the requested words. Their failure is not missing labels.

DPO step 735 finishes inside 280: 10 of 10 confirmation posts and 3 of 3 extra-seed posts. Lexical topic hits are 5 of 10 and 1 of 3. The confirmation misses are customer success, enterprise, scaling, growth efficiency, and product-market fit. The hits include frequent hiring and leadership, thin churn and pricing, and outside-taxonomy metrics. The extra seed then misses frequent leadership and outside-taxonomy enterprise, and hits thin product-market fit. One draft per cell. The second seed reverses the first on leadership.

That pattern does not say the thin cells are the cause. A frequent topic can miss on the next seed, and a thin topic can hit. The measured X deficiency for the length-capable checkpoint is unstable topic adherence, including generic short posts, on frequent, thin, and outside-taxonomy subjects. Incorrect length is not its failure. Incomplete writing is not its failure: all 13 of those posts were finished under v2.

LinkedIn topic hits are higher for the same checkpoint: 8 of 10 confirmation posts. The misses and the one over-limit post are spread across hiring, efficiency, product-market fit, and enterprise, again one draft each. The blind screen read of the retention LinkedIn draft found a real drift onto SaaStr sponsors and Platinum Partners. The lexical groups for that prompt look for customer and renewal language, and that draft missed them. So at least one LinkedIn failure is generic or off-subject content, not length. Confirmation LinkedIn drafts were not reread blind.

Broad versus specific was not a separate axis in the scored table. The panel subjects are specific requests inside the families above. No second, broader wording of the same family was generated.

## Whether more labels are warranted

Another full-corpus labeling campaign is not warranted. The unanchored posts are legitimate context-free persona supervision. Relabeling them with the same anchors would mostly reproduce the same rejections.

A targeted relabel of the thin cells is also not warranted by this tournament. DPO step 735 already writes on-length X posts, and its topic misses are not confined to founder-led sales, product-market fit, LinkedIn churn, or pricing. Those cells are thin in the curriculum, and that remains true. The generation evidence does not show that filling them would fix the misses on leadership, customer success, scaling, or enterprise.

The open question is whether a later preference set, built from drafts that miss the requested subject, would teach topic adherence on the checkpoint that already has the length. That is a training proposal in `ADDITIONAL_TRAINING_RECOMMENDATION.md`. It is not a labeling campaign, and it was not run.
