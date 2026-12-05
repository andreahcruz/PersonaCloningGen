# Evaluation redesign

October 2026 stays frozen. Selection policy can change around it. The unused 16+16 blog test file from `EXP-20261118-001` stays unused until a finalist exists.

## Why the current rule keeps the baseline

Full-draft style distance is a z-score over function words, sentence length, punctuation, and digit density (`host_finetune/voice_distance.py`). Jangra et al., local arXiv:2508.06374v2, argue that single automatic metrics do not track style personalization. Our own runs illustrate the practical form of that warning: loss and citation rate move while the style interval includes zero (`EXP-20261118-002`). Digit rate is one of the style features, so invented numbers can look like the author.

Length is a second channel. Square-root training shortened articles by 372 words and moved article style closer (`EXP-20261113-001`). `EXP-20261116-003` was significant on full text and not on the first 100 words. Fixed-length style is reported and is not the promotion rule.

Social "topics" in `EXP-20261118-003` are one LinkedIn instruction and one X instruction, repeated. The bootstrap treats seeds as independent. The 30-topic gold file is a real topic set and has 184 gold-family training rows (TASK-002, recorded in `docs/project/state.json`). It can compare systems. It cannot certify generalization.

Checkpoint choice on the three-epoch run used an eight-prompt screen and then a pre-registered rule. That avoided crowning step 500. The 32 prompts have still been reused across epochs and half of the seed-43 blog slice. Uncertainty intervals ignore that reuse.

## Decision framework

Use these words exactly.

| Word | Meaning |
| --- | --- |
| No demonstrated gain | The interval for the primary endpoint includes the minimum meaningful improvement, or the point estimate misses it |
| Equivalent on a metric | The entire interval lies inside the margin |
| Harm | The interval lies outside the margin on the worse side |
| Design rejected | Harm, or a pre-registered gate failure, under an isolated intervention |
| Concept open | The run was confounded, invalid, or not powered |

**Minimum meaningful improvement**, pre-register per endpoint, do not retune after seeing the arm:

- October style and perspective: 0.05 closer, the margin already used in `EXP-20261118-001`.
- Non-inferiority margin if another endpoint is primary: style not worse than +0.05, and the interval not consistent with a regression above +0.02. Same shape as that plan.
- Unsupported-link rate and stock-opening rate: 0.10 absolute, only after the scorer is frozen on saved drafts so the margin is not fit to the winner.
- Claim support, when retrieval is on: do not require style to improve. Require style non-inferiority if the mode is "persona," or report it as a separate factual mode if style is harmed.

**Matched conditions.** Same prompts, same decoding, same evidence IDs, same budget. One intervention. An extra epoch is not a match for a new loss.

**Sampling.** One prompt per source family. Blog, LinkedIn, and X reported separately. Social prompts must differ in topic text. Repeated generic lines are a single cluster.

**Size.** The one-epoch style interval on 32 prompts was about 0.15 wide. A 0.05 style effect is not resolved at that n. For a pilot, use 12 prompts to see large effects (the social-expansion effect was about 0.25). For a training-method claim of a 0.05 style gain, either accept a wide interval and a hard gate, or budget on the order of 100 family-disjoint prompts. Rough sizing: if the paired-difference standard deviation is about 0.22 (a 0.15-wide 95% interval at n=32 implies a standard error near 0.04), detecting 0.05 with a two-sided interval that excludes zero wants n around (2.8 × 0.22 / 0.05)^2 ≈ 150. That generation pass is several hours at the 90-minute-per-32-drafts rate already measured, and it is too expensive to repeat for every idea. Spend it once, on a finalist.

**Seeds.** Decoding seed is not a training seed. A claim that a training method beats checkpoint 250 needs two training seeds after a development gate. Seed 43 showed the original recipe's loss is stable and its X wording is not identical. One seed can reject a large harm (the +0.25 social result). One seed cannot prove a small gain.

**Equivalence.** If the interval is wider than the margin, write "not demonstrated." Do not write "the same." Promote only on a confirmation set scored once. The 32-prompt file is development. The unused 16+16 file is confirmation for blog. It is not large enough for a 0.05 style proof. It is large enough to reject a large invention or style regression. Say that in the promotion rule so a noisy tie is not sold as optimality.

**Quality gates before any score counts.** Extractor or retrieval provenance frozen. No gold article in the context of its own prompt. No family overlap with training. Copy gate and citation scorer defined before generation. Host-RAM resume must not repeat a window (the raw-text run already archived one repeated-window attempt).

## Practical sample plan

| Decision | n | Training seeds | GPU |
| --- | --- | --- | --- |
| Rescore saved drafts | 0 new | 0 | None |
| Pipeline pilot, large effects only | 12 prompts × 4 adapters × 2 pipelines | 0 (decode seed fixed) | On the order of 12×4×2 × (93 minutes/32) ≈ 4–5 hours if the 2,008-token blog budget is cut to the pilot budget below |
| Style-exemplar add-on | 12 prompts × 2 finalists | 0 | About 1 hour |
| Training gate | 32 existing development prompts | 1, plus a matched control arm | A few hours of train plus ~3 hours of generation |
| Second training seed | same 32 | 1 more | Same again, only if the gate passes |
| Confirmation | unused 16+16 blogs, once | the surviving seed pair if the claim is about training | About 3 hours. Do not add LinkedIn to this file |

Pilot decoding budget: blog 800 new tokens, LinkedIn 320, X 120, so the pilot measures a controlled length rather than the cap-truncation regime of the 768-token October panel. Report sentence-final rate beside it. Do not pretend the short budget is the production article.

## Separate goals

Do not average these into one utility and then forget the parts.

| Goal | Primary | Guardrail |
| --- | --- | --- |
| Blog quality | Fixed-length style and sentence-final completion | Unsupported specifics, copy gate |
| LinkedIn | Style on distinct topics, length inside a stated band | Stock opening |
| X | One post under a word cap, distinct topics | Style non-inferiority |
| Perspective | October perspective, by format | Not a substitute for facts |
| Factual mode | Claim support against retrieved spans | Style reported separately; copying the span fails a different gate |
| Latency | Tokens per accepted draft, host-RAM failures | A method that only works in a 16k training job and OOMs at decode is not selected |

One multitask adapter remains the blog baseline. It is not assumed to be the LinkedIn or X model. Those formats get their own rows. A single winner is allowed only if it is non-inferior on every row that the product claims.
