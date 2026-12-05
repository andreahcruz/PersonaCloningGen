# Negative-result validity audit

A failed comparison retires a specific design. It does not retire a family of methods. This file applies that rule to the results in `HISTORICAL_EXPERIMENT_MATRIX.md`.

## Invalid or non-tests

**Neutral rewrites are not preference optimization.** `EXP-20261117-003` found 56 hard failures in 150 saved pairs: copied spans, meaning drift, and a rewriter tic. The generator was not updated. ASTRAPOP's DPO result and any future prefix-DPO remain untouched.

**Title-matched draft versus full article is not a preference pair.** `EXP-20261115-008` passed 1 of 24 automated gates. The rejected side cannot contain the article's facts because the prompt did not. Stopping DPO there was correct. It is not evidence that preferences cannot be built from a shared prefix.

**All-blog training cannot be judged on the frozen validation split.** `EXP-20261117-006` notes say validation and test blogs in that file are training text. `EXP-20261117-008` rebuilt a held-out set. Quotes of "no gain" should cite 017-008, not a score on the contaminated split.

**Raw-text transfer is not a pure test of "style adapters cannot work."** `EXP-20261116-001` changed the base checkpoint, the delimiter, the absence of a title, the step count, and the token dose. The notes say so. The fair conclusion is narrower: that transfer, scored with October style, lost to checkpoint 250, including on the first 100 words, so the loss is not only length.

## Narrow negatives that are real

**This social expansion hurt.** `EXP-20261117-005` style +0.245 versus checkpoint 250, interval above zero, with the damage concentrated on LinkedIn and X. The design also lengthened the cosine and used automatic topics. Retire "append accepted social posts to the blog mixture." Do not retire "a social-only adapter with audited topics."

**This length reweight hurt opening perspective.** `EXP-20261113-001`, interval above zero. Retire square-root weights on the full mixture. The named follow-up, square-root on articles and continuations only, is still open and low priority.

**Deleting EchoSign from short visits did not delete the opening.** `EXP-20261114-002`. The articles are sufficient. The complementary article holdout is still the right test.

**Dense retrieval on by default hurts checkpoint 250's style and supplies claims.** `EXP-20261114-004`. Retire "always retrieve" for the persona path. Do not retire retrieval as a separate factual mode, and do not conclude that every adapter interacts with retrieval the same way. The base model moved closer, not farther.

**Three-epoch confirmation increased citation artifacts.** `EXP-20261118-002`, citation-rate difference +0.125, interval above zero, on the pre-registered checkpoint. That is harm on one guardrail, not proof that step 500 would have failed. The screen was not allowed to pick step 500. Leave the screen's best step unconfirmed rather than calling it a hidden win.

## Inconclusive ties

Seed 43, one-epoch blog SFT, three-epoch style, staged order, and the held-out all-blog style comparison all have style intervals that include zero against checkpoint 250. Under the framework in `EVALUATION_REDESIGN.md`, those are failures to demonstrate a 0.05 style gain. They are not equivalence proofs, because several intervals are wider than ±0.05. Example: one-epoch style [−0.080, 0.073] (`EXP-20261118-001`). A 0.05 improvement is inside that interval. The correct sentence is "this design did not clear the bar," not "no better weighting exists."

## Overconfident sentences to retire

- "The 4,000-visit recipe is optimal." Seed 43 shows it is reproducible.
- "More data does not help." The full-corpus and expanded-social runs show those two additions did not help on this metric. Fact-bearing prompts were not the addition.
- "Style transfer failed, so train only with chat SFT." The transfer failed on October style and won on the writing judge in `EXP-20261116-001`. The metrics disagree. The method family is not closed.
- "DPO does not work here." DPO was not run.
- "Retrieval cannot improve a weaker adapter." Base-plus-dense style (0.906) is closer than base-off (1.043) and still worse than checkpoint 250 off (0.568). Weaker-plus-RAG did not win. Weaker-plus-RAG did move. Seed 43, the blog-only adapter, and the raw-text adapter have no retrieval cross.

## What would make a future negative stick

A negative that should remove a concept from the roadmap needs all of the following: the intervention isolated, the data gate passed, at least two training seeds if the claim is about a training method, a development sample large enough that the interval is narrower than the margin, and a confirmation set touched once. None of the inconclusive style ties meet the two-seed and interval-width conditions. The social-expansion result is close: one seed, but the interval is far from zero (+0.188 to +0.305). That one can stand as a design rejection without a second seed. A claim that "no social training can help" cannot.
