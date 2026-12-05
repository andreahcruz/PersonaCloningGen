# Qualitative findings

Four saved checkpoint-250 production drafts compared with four new base-model drafts. Same prompts, seeds 250–253, temperature 0.7, top-p 0.9, repetition penalty 1.15, and a 2,008-token cap. No adapter on the base run. Checkpoint 250 was not regenerated. Observations below are readings of these drafts. They are not a statistical result.

## 1. Is checkpoint 250 visibly more author-like?

On these four drafts, yes, at the level of surface voice and the existing style distance. The base model writes headed lists, “Dear SaaSstr,” a signature “Jason,” and “share your thoughts below.” Checkpoint 250 writes shorter sentences, contractions, ARR thresholds, and the Dear SaaStr answer shape. Its full-draft style distance is lower on every draft (0.471–0.713 versus 1.477–2.155). That matches the earlier October finding that the base model sits farther from the reference, and it does not by itself make these four drafts good arguments.

## 2. Are the arguments more coherent?

Not in these examples. The base drafts keep one recommendation each, usually by staying general. Checkpoint 250 is less coherent where it tries to sound specific:

- RevOps: wait until about $5M ARR, then, after the update note, do not hire a VP before $1M ARR.
- Procurement: the speaker is a founder who skipped procurement and also the vendor who closed and then lost the $400K deal.
- Second product: the rule is “wait until the first product renews without the founder,” and the story is investors replacing a CEO.

The usage-pricing draft does not contain that kind of contradiction. It changes register instead.

## 3. Do both models generate unsupported anecdotes?

Yes. The base model says it scaled “my own company (Salesforce.com)” and that it has talked to hundreds of founders. Checkpoint 250 adds a Salesforce VP-pay memory, a $20M / $400K meeting, and a marketing-automation investment. The base model’s other examples are more often marked as hypothetical. Neither set was matched to a train passage in the previous forensics pass, and this comparison did not repeat that search.

## 4. Are abrupt register changes specific to checkpoint 250?

The sharp ones in this set are. Checkpoint 250 restarts after “an updated version of here” and, in the pricing draft, drops into a seven-heading memo before returning to the reply voice. The base drafts stay in one listicle register. Their problem is that the register is generic throughout, not that it switches.

## 5. Do endings improve?

No, not as a set. The base drafts end on a question, a sign-off, a restatement, or a comment prompt. Checkpoint 250’s RevOps draft points at a missing session. Its second-product draft stops on a title and a parenthetical, and the existing sentence-final check is false. The usage and procurement checkpoint drafts do end on a sentence. A finished sentence is not the same as an ending that matches the argument.

## 6. What improves in these examples?

The measurable change these functions record is distance to the validation reference: style, fixed-200 style, and perspective are all closer for checkpoint 250. The readable change is the same one: more of the short, hedged, SaaS-specific reply, and less of the generic outline. Topic coverage does not move with that. The base draft covers more of the usage-pricing title words and slightly more of the procurement title words.

## 7. What remains unresolved?

Checkpoint 250 still contradicts itself, changes speaker, inserts unsupported first-person episodes, and breaks into a generic memo or a broken update note. Fine-tuning on this evidence moved the surface toward the author and did not fix argument consistency. The base model’s consistency is the consistency of a general answer, including a false claim that the writer scaled Salesforce.
