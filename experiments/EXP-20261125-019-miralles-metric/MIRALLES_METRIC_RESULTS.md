# Miralles OSST as an auxiliary metric

OSST is a probability score, not a decoding method and not a trained generator. For a styled anchor and a candidate, the local prompt is the paper's one-shot form: neutral anchor, styled anchor, neutral candidate, then the candidate as the scored continuation. nOSST-ZS subtracts the candidate's probability given only its own neutral text. The October evaluator was not modified. This comparison is `EXP-20261125-019`. The earlier six-example probe remains `EXP-20261125-014`.

The scorer is checkpoint 250. The anchor is one Lemkin passage. The short candidate reuses that anchor's neutral text, so its nOSST is not a clean length experiment.

| Candidate | Words | OSST | nOSST-ZS | October style | Wegmann cosine to the anchor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Second Lemkin passage | 21 | −3.223 | −0.052 | 2.547 | 0.207 |
| Content-matched paraphrase | 9 | −1.515 | −0.450 | 4.191 | 0.907 |
| Eight-word Lemkin slice | 8 | −0.050 | +3.068 | 4.715 | 0.081 |
| Checkpoint 250 draft | 29 | −0.464 | −0.120 | 2.207 | 0.351 |
| Base-model draft | 34 | −1.603 | −0.200 | 1.441 | 0.150 |
| Twain opening | 25 | −1.646 | −0.516 | 4.706 | 0.455 |

Ignoring the short slice, nOSST-ZS ranks the other Lemkin passage above the checkpoint draft, the base draft, the paraphrase, and Twain. That is same-author above different-author on this one pair. The earlier probe had ranked a paraphrase above a same-author pair, so the ranking is not stable across the two small sets.

October style, where lower is closer to the blog profile, ranks the base draft closest and the authentic second passage only third. Wegmann cosine ranks the paraphrase first, at 0.907, above the other Lemkin passage at 0.207. The three scores do not agree.

Neutralizer quality is poor. The paraphrase and its "neutral" rewrite are both 9 words. The checkpoint draft and its rewrite are both 29 words. The base draft shrinks from 34 words to 9. The short slice was not given its own neutralization. Length and neutralizer failure move OSST, especially the +3.068 on the eight-word slice.

OSST is kept as a separately versioned exploratory evaluator in this experiment. It does not replace the frozen October functions, and it is not a generation strategy.
