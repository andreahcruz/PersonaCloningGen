# Untested hypotheses

Status labels: **untested** means no run implemented the contrast. **confounded** means a related run changed several things and the hypothesis is still open. **tested, negative** means the contrast was close enough that repeating it needs a new reason.

## Data condition

**H1. Title-only complete-article loss teaches invented specifics.** Untested as a training contrast. The behavior is measured: fake links on held-out titles (`EXP-20261117-008`), stock autobiography on generic social prompts (`EXP-20261114-001`). Every instruct SFT kept the title or the generic line as the condition. No run put an extractive fact list in the user turn and left the authentic prose as the target.

**H2. Dear SaaStr questions and conventional essays should not share one prompt template.** Untested. The census separates them (`EXP-20261118-001`: 159,319 versus 2,083,640 complete-article tokens). Held-out scoring already shows different failure modes (Dear SaaStr copying versus conventional letters that open "Dear SaaStr"). No training run used a different loss mask or a different prompt family for the two.

**H3. Holding out the 82 EchoSign/Adobe complete articles removes the "So I had" opening.** Specified in `EXP-20261114-002` and not run. The auxiliary-only removal was tested and failed. This is the complement, not a repeat.

**H4. Training on citation and related-link tails is sufficient to produce fabricated links.** Plausible, not isolated. 144 of 1,642 train blogs have a related marker in the last 400 characters (`EXP-20261114-001`). No run stripped those tails and retrained.

**H5. A continuation whose prompt contains a long authentic prefix, not a 280-character quote, learns voice conditional on content.** Untested. Current continuations quote at most 280 characters (`relabel_continuations.py`). The target still contains undetermined facts.

## Objective

**H6. Example-balanced or format-balanced loss inside mixed windows.** Partially tested. Square-root weights (`EXP-20261113-001`) are a compromise, not example-mean, and they lost on opening perspective. Pure example-mean, which would give an X post the same gradient as an article, was not run. The square-root report explicitly warns that equal example weights would raise the opening share further. Do not run example-mean on the current mixture.

**H7. Square-root weights on articles and continuations only, openings left on token-mean.** Named in `EXP-20261113-001` and not run. Lower priority than H1. It tweaks a loss that already matches surface style.

**H8. Prefix-controlled preference: authentic continuation versus the model's own continuation of the same prefix.** Untested. `EXP-20261115-008` compared title-conditioned drafts with full articles and did not get preference labels (1 suitable pair of 24). `EXP-20261117-002` and `EXP-20261117-003` used neutral rewrites as negatives; the rewrites copied phrases, drifted, and kept a "However" fingerprint. Those failures do not touch a preference whose positive is a source span and whose negative is a model draft given the same preceding sentences. Copying risk remains and needs a gate.

**H9. Continued training from checkpoint 250 at a lower learning rate, rather than a fresh LoRA.** The expanded-topic run (`EXP-20261116-003`) resumed a new mixture from an early checkpoint of a new run, not from step 250, and finished farther on style (+0.034). Fresh blog LoRAs tied checkpoint 250. Nobody has taken the retained weights and trained a short, low-rate continuation on a new condition. That is the cheapest way to test H1 without asking a random LoRA to relearn the blog register.

**H10. Separate adapters for blog and for social, with social loss not diluted by articles.** Untested. Joint training either starves social tokens (checkpoint 250, 3.6%) or, when social visits are added, moves social style the wrong way under weak topics (`EXP-20261117-005`). A social-only adapter still needs prompts that name a real post topic. Automatic labels are not that dataset yet (`EXP-20261115-007`: zero human approvals).

**H11. Rank, alpha, or target-module changes.** Untested. All competitive runs used r=16, alpha=32, seven modules, dropout 0. Low priority until the condition and the metric can show a difference.

**H12. A second seed of blog-only training.** Not run, and the handoff forbids it without authorization. Seed 43 of the original mixture did not move pooled scores. Another blog-only seed is unlikely to answer H1.

## Decoding and inference

**H13. Banning URL and handle patterns at decode time reduces citation artifacts without a style regression.** Untested. The artifacts are measured. This does not teach reasoning. It is a product control worth a no-train A/B on saved prompts.

**H14. A stock-phrase logit penalty ("So I had", EchoSign) when the prompt lacks those strings.** Untested. `EXP-20261114-002` shows the phrase is not required in the auxiliary data. A decode penalty would test whether the prior can be suppressed without deleting the articles.

**H15. The generation ceiling and repetition penalty, not the adapter, cause mid-sentence blog endings.** Partly measured. `EXP-20261117-001` and `EXP-20261116-004` change budgets and completion counts. Checkpoint 250 often hits the cap on the older six-article suite (`EXP-20261114-003`: 3/6 cap). No run has selected an adapter under a sentence-boundary stopper while holding the weights fixed. Completion gains in `EXP-20261117-008` (all-blog conventional sentence-final +0.25) came with a different adapter, so they are not a pure decode result.

## Evaluation hypotheses that block training decisions

**H16. Full-draft style distance is saturated for this adapter family.** Supported, not closed. One-epoch and three-epoch blog SFT, the staged reorder, and seed 43 all have style intervals that include zero against checkpoint 250, while loss, length, citations, or X wording still move. A metric can be saturated and still be right that those runs did not improve voice. The open question is whether a voice change the metric cannot see is sitting in the saved drafts. H16 is testable by rescoring saved drafts with unsupported-specific and stock-opening rates. No new training.

**H17. Fixed-length style would have changed a retain decision.** Partly tested per run, not applied as a rule. `EXP-20261116-003` is the clearest split between full-text and first-100-word intervals. `EXP-20261113-001`'s article style win coincided with shorter articles. Re-scoring old suites under a joint rule was not done in this review and does not require generation.

## Explicitly not worth repeating

- Another 250-step replay of the 4,000-visit file at a new seed. Done (`EXP-20261118-003`).
- Another epoch of title-only blog SFT from a fresh LoRA. Done through three epochs (`EXP-20261118-002`). The style screen's best step was not a 32-prompt win.
- Neutral rewrites by Qwen as contrastive negatives. Done, and the negatives are not meaning-preserving (`EXP-20261117-003`).
- Raw-text LoRA on the base model, merged in behavior onto instruct, with blogs or blogs-plus-social. Done (`EXP-20261116-001`, `EXP-20261116-002`). A new attempt needs a different transfer than "add the delta and score October style."
- Topic-free wording of the same social targets. Done (`EXP-20261113-002`).
- Article-first reorder of the same 4,000 rows. Done (`EXP-20261114-003`).
- More automatic social labels inside the token-mean blog mixture. Done well enough to see harm (`EXP-20261117-005`), not well enough to blame the labels alone.
