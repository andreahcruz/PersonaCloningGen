# Why checkpoint 250 works, and what that does not mean

Adapter: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.
Experiment: `experiments/EXP-20261111-010-multitask-training`, segment-006, global step 250.

"Works" here means: on the metrics this project has actually used, later adapters have not cleared a pre-registered bar against it. It does not mean the recipe is the best reachable author model.

## What it is

Verified. A fresh rank-16 QLoRA on Llama 3.1 8B Instruct, 4-bit, trained with assistant-only token-mean cross-entropy for 250 optimizer steps on 4,000 ordered visits. Supervised tokens: 2,986,457. Blog tasks are 96.4% of that token mass (articles 68.6%, continuations 20.2%, openings 7.6%; `EXP-20261113-001` final report). The prompts are publication titles for blogs and two generic lines for X and LinkedIn. Documents are full chat sequences up to 16,384 tokens, not the older 512-token chunks.

## Why this recipe beats the previous relabel adapter

Verified comparison, limited suite. `experiments/EXP-20261114-001-corpus-repetition-audit/final_report.md`: the relabel adapter writes in a similar register, stops short, and echoes length instructions. Checkpoint 250 is the first adapter in that comparison that regularly continues a full article, and its article style is closer than the relabel adapter. `EXP-20261112-001` recorded an overall style distance of multitask minus relabel −0.287, interval −0.519 to −0.081, median −0.009. The mean moved; the median barely did. The gain is real on that suite and uneven across prompts.

The mechanism that fits those facts: the loss is dominated by long authentic articles, the targets are not cut at 512 tokens, and the instruct chat template stays in place so the title still conditions generation. The relabel path optimized a different length regime. Checkpoint 250 did not discover a better author by searching hyperparameters. It changed the unit of supervision from a short chunk to a document.

## Why the loss is reproducible

Verified. Seed 43, same 4,000 visits, same 250-step horizon (`EXP-20261118-003`). Mean loss by 50-step bands stays within 0.007. Largest step gap 0.010. Dropout is 0 and the sampler is sequential, so a new LoRA draw does not reshuffle the data. Pooled style and perspective intervals against checkpoint 250 include zero. The X gap favors checkpoint 250 and is one shared instruction, not a topic sample.

Reproducibility under a second initialization is evidence the objective is smooth and the order is fixed. It is evidence against "we got lucky with seed 42." It is not evidence against a different objective.

## Why several later runs lost, without proving optimality

These are separate mechanisms. Collapsing them into "more training does not help" is the conclusion this review rejects.

**The gradient is a blog gradient.** Short posts are 3.6% of token-mean loss. Square-root weighting (`EXP-20261113-001`) raised openings and short posts and moved opening perspective away from the author by 0.137, interval excluding zero, while articles got shorter. The token-mean mix "works" for long articles because it barely spends updates on anything else. That is a bias toward the primary format, not a proof that social writing was learned.

**Generic social prompts have no topic to fit.** Extra authentic social posts (`EXP-20261117-005`) still sit under weak or automatic topics, inside windows that each still contain a complete article, on a longer cosine. LinkedIn and X style moved away (+0.442 and +0.221). Blog style also moved away, by less (+0.072, interval excluding zero). More social supervision changed the stop behavior (LinkedIn drafts became short). It did not test "good social instructions."

**Surface style saturates before factual behavior does.** One epoch and three epochs of train-only blog SFT (`EXP-20261118-001`, `EXP-20261118-002`) land inside the noise of checkpoint 250 on style and perspective. Training loss fell (2.318 in the first 50 steps to 2.025 over steps 151–215). The eight-prompt style screen moved around and the 32-prompt confirmation did not. Citation artifacts and Dear SaaStr 8-gram overlap did move, in the wrong direction for promotion. The model can keep changing its specifics while the z-score stays put. Retaining checkpoint 250 under that rule is correct operation of the rule. It is not a demonstration that the weights are finished.

**Raw next-token style on the base model is a different task.** `EXP-20261116-001` applied a blog-only base LoRA to the instruct model. Pooled style was +0.368 versus checkpoint 250, and the first 100 words were also worse. Versus the unmodified instruct model, pooled style included zero. Writing-quality scores went up. The run's own notes say the comparison changes initialization, objective, data, tokens, and schedule together. The result rejects that particular transfer. It does not reject "separate style from instruction" as a family of methods, and it does show the October style score and the writing judge can rank models in opposite orders.

**Schedule order was not the missing trick.** `EXP-20261114-003` reordered the same 4,000 rows, article-first, and did not move style or perspective off zero. Task adherence missed its gate. Format-pure windows also changed how many Adam steps each format received. The null is "this reorder did not win," not "order cannot matter."

## The behavior that should not be called success

Verified on small sets, consistent across runs.

On an underspecified LinkedIn prompt, checkpoint 250 opens with an autobiographical "So I had" story. The base model and the relabel adapter do not. Removing that story from auxiliary visits does not remove the behavior; the 82 complete EchoSign/Adobe articles are enough (`EXP-20261114-001`, `EXP-20261114-002`). On held-out titles, checkpoint 250 emits tweet and `t.co` strings that are not in the prompted article (`EXP-20261117-008`). Conventional titles are sometimes answered as Dear SaaStr letters (6/40 for checkpoint 250 on the conventional stratum).

Those are the fingerprints of title-to-article cross-entropy plus a repeated autobiographical prior. They sit beside a style distance that can still look good. A recipe that produces them is a strong baseline. It is a poor definition of done.

## What is actually carrying the quality

Strong hypothesis, tied to the ablations.

1. Full-document blog targets on the instruct template, so the model learns to keep writing in a blog register when given a title. Removing document-level supervision (the relabel chunk regime) loses length. Removing the instruct conditioning (raw base-model loss) loses the October style match.
2. Token-mean loss, so articles dominate and the style features, which are blog-like, stay close to the blog reference.
3. A light continuation/opening mixture. Dropping it entirely (`EXP-20261115-001`) made style worse by 0.057 with an interval above zero, under a confounded step budget. Raising its weight too far (`EXP-20261113-001`) hurt opening perspective and article completion.
4. Stopping at one pass. A second and third epoch did not buy style and did buy citation-rate movement (`EXP-20261118-002`: step 429 citation rate +0.125, interval above zero).

None of these say the title is a sufficient condition for the facts in the target. That is the hole. Checkpoint 250 works as a long-form style prior. It does not work as a topic-conditioned reasoner that refuses unsupported specifics, because nothing in the loss or the selector asks for that.
