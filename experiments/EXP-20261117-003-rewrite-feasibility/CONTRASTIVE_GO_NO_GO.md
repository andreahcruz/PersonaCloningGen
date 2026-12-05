# Stop this contrastive method

The five conditions for continuing were content that stays put, a real style difference, fewer synthetic tics, a family-disjoint split that can still be used, and a second rewriting process a later classifier could be tested against.

The corrected checker is better than the capitalized-token rule. `$200k` matches `$200,000`. `$4` next to `$4m` does not. A dropped `100x`, `$400m`, or `20%` is a hard failure. Title-case headings are no longer people. That was worth doing, and it does not make the negatives good training text.

On the 150 saved pairs, 56 still fail hard and 17 are content-ok. One of the 17, `blog-022`, drops “Chris” and the checker cannot see a one-word name. Ten of the old suitable pairs are warnings because of “However” or a small notation difference. The 43 capitalization-only pairs do not become valid: 8 of them fail a real figure, year, or name check.

On the 20 new drafts, shared-word overlap fell and two figure failures were repaired. Six drafts still fail hard. “However” is still in 9 drafts after a correction that was told to remove it. One draft invents “Feature Development Engineer” for FDE. The four Llama 3.2 rewrites miss names, figures, negation, or length, and one of them also says “However.”

A later classifier would still be able to separate these negatives by connective, punctuation, and leftover copies. Those cues would not travel to a checkpoint-250 draft, which does not write like this prompt. Family-disjoint splits exist in the source data. They do not rescue a negative that is defined by the rewriter.

Pause neutral-rewrite contrastive learning. Do not train a discriminator and do not build DPO pairs from these texts. Checkpoint 250 stays the generator. Further author-style work should stay on that generator’s decoding and completion behavior, not on another rewrite batch.
