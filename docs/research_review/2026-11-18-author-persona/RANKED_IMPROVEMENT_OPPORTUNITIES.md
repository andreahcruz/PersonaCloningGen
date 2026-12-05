# Ranked improvement opportunities

Five interventions, best first. Rank is expected change in authorial usefulness per GPU-hour, given the experiments already run. Fashionable objectives that this repo has already broken are not listed here; they are in `UNTESTED_HYPOTHESES.md` under "not worth repeating."

Checkpoint 250 remains the baseline in every row. Nothing here is authorized to run.

## 1. Extractive-brief conditioning of the same authentic articles

**Hypothesis.** The model invents anecdotes, figures, and links because the user turn does not contain them and the loss still requires them. Putting a deterministic fact list in the prompt, and leaving the article as the target, teaches voice conditional on supplied facts.

**Mechanism.** Cross-entropy stops paying the model for emitting a number or a name that the brief already licensed, and starts paying it for the sentences around those facts. Title-only inference is scored as a separate condition so we can see whether the behavior transfers when the user has no facts.

**Evidence for.** Prompt construction is title-only or generic (`prepare.py`, `instruction_for`). Held-out drafts contain citation strings absent from the prompted article (`EXP-20261117-008`). More title-only epochs move citation rate and source overlap without moving style (`EXP-20261118-001`, `EXP-20261118-002`). Raw-text training, which removed the condition entirely, did not fix October style (`EXP-20261116-001`).

**Evidence against.** Complete-article targets are what made long blogs appear (`EXP-20261114-001` versus the relabel adapter). A brief that is too detailed becomes a copy task. Dear SaaStr titles are already questions; a brief may be redundant there and harmful if it overrides the question.

**Already tested?** No. Related runs changed mixture, schedule, or base model. None changed the information in the user turn while holding the target fixed.

**Change.** From checkpoint 250, two matched short continuations on the same train-only blogs: arm A repeats the publication-title prompt; arm B uses title plus a token list of numbers and proper names extracted from the target, with an instruction to use only those. Same step count, same learning rate, same order. No social rows. No rewritten articles.

**Work.** A CPU extractor and a visit file. No new labels from a model. Reuse the EXP-010 worker's mask checks.

**Cost.** On the order of the seed-43 run's throughput (about 712 supervised tokens per second in segment-006; the square-root run measured 722.8). Sixty article-heavy steps are a few GPU-hours per arm if host RAM stays up, plus one validation generation pass. Plan a host-RAM stop. Do not raise the 16,384 cap.

**Risks.** Arm B can look faithful only when the brief is present. Title-only behavior can get worse. The extractor can leak full sentences if it is sloppy. Extra steps alone can move citations, which is why arm A exists.

**Measure.** Primary: rate of numbers, URLs, and handles in the draft that are absent from the prompt, on title-only and on brief-conditioned inference separately. Secondary: frozen October style and perspective, first-200-word style, stock-opening rate, 12-word copy gate. Do not change the October code.

**Abandon if.** On the validation titles, arm B does not reduce unsupported specifics relative to arm A in the brief-present condition, or October style moves away from checkpoint 250 by more than 0.05 with an interval that excludes zero. Also abandon if the brief's tokens overlap the target in long verbatim spans (the condition is contaminated).

## 2. Score invention and stock openings on drafts we already have

**Hypothesis.** The retain decision is blind to the failures readers actually hit, so another style-tied SFT will be interpreted as "no headroom."

**Mechanism.** This does not change the model. It changes which future difference is allowed to count. Unsupported specifics and "So I had" / EchoSign openings are computable from saved generations and prompts.

**Evidence for.** Style intervals include zero while citation counts and 8-gram overlap move (`EXP-20261118-002` final comparison). Stock openings were hand-counted on six prompts only (`EXP-20261114-002`). Social "topics" in the seed suite are one instruction (`EXP-20261118-003`).

**Evidence against.** The failures may be small in rate and large in salience. A new metric can be gamed by a model that omits all numbers, including legitimate ones, and looks "safer" while sounding generic.

**Already tested?** The pieces exist inside individual experiments. They are not a frozen side score applied to every adapter.

**Change.** A read-only scorer over saved JSONL. No generation, no weight load.

**Work.** One script, a frozen stoplist, a report. GPU time: none.

**Risks.** Overfitting the scorer to checkpoint 250's known tics and then declaring a later model better because it avoids those strings.

**Measure.** Report the rates. Do not promote an adapter from this pass.

**Abandon if.** The rates do not separate checkpoint 250 from the all-blog adapter and the three-epoch checkpoint on the 32-prompt set. In that case invention is not a stable automatic signal and the training experiment needs a human panel first.

## 3. Hold out the EchoSign and Adobe Sign articles

**Hypothesis.** The generic autobiographical opening is carried by the 82 complete articles that contain those names, not by the short auxiliary repeats.

**Mechanism.** If the opening disappears when those articles are replaced by other eligible complete articles, the prior is a data concentration (6.2% of tokens, `EXP-20261114-001`) and can be down-weighted. If it remains, the prior is the broader "So I had" narrative habit of the corpus and deletion of one company name will not fix it.

**Evidence for.** Auxiliary-only removal failed (`EXP-20261114-002`). The base and relabel models do not show the opening. The complement experiment is already specified in that report.

**Evidence against.** Those articles are authentic and stylistically on-distribution. Removing them can move October style for a reason that has nothing to do with the anecdote. Replacement articles change token count slightly.

**Already tested?** The auxiliary half was tested. The article half was not.

**Change.** Fresh LoRA or a short continuation from checkpoint 250. One change: swap those complete-article visits for unused eligible articles. Keep openings and continuations as in the original plan. Same 250-step budget only if starting fresh; if continuing from checkpoint 250, use a short horizon so the test is "can we unlearn the prior," not "can we retrain."

**Cost.** A full fresh 250-step run is about 70 minutes of optimizer time at the measured ~712 tokens/s, plus generation, and it has historically been interrupted by host RAM. A 60-step continuation is the version that fits a bounded budget.

**Risks.** Confounded with "different articles" if the replacements are not matched on length. Small LinkedIn sample can miss the opening by chance.

**Measure.** Stock-opening rate on a frozen set of generic and specific social prompts, and on blog titles that do not mention EchoSign. October style must not regress under the same 0.05 rule.

**Abandon if.** The stock-opening rate does not fall, or style regresses. Do not follow it with a broader proper-noun purge.

## 4. Prefix preference against the model's own continuation

**Hypothesis.** Preference learning failed because the negatives were rewrites, not because a preference against this model's errors cannot be built. Given a real prefix, the authentic continuation is the preferred completion and checkpoint 250's sample is the rejected one, when automatic checks say the sample drifted.

**Mechanism.** The prefix pins the facts. The preference pushes probability toward the author's next sentences and away from the model's invented ones. This is not DPO on a title-versus-full-article pair, which `EXP-20261115-008` correctly refused (the draft cannot know the article).

**Evidence for.** Rewrite negatives were unsafe: 56 hard failures and 17 content-ok pairs in the rescored 150 (`EXP-20261117-003`). Title-matched pairs produced 1 suitable of 24 (`EXP-20261115-008`). The hypothesis those runs were designed to test was not the prefix hypothesis.

**Evidence against.** Author-versus-model preferences increase verbatim copying. LoRA DPO on 8B can collapse into the preferred phrasing. The prefix must be long enough that the continuation is determined, which current 280-character quotes are not.

**Already tested?** No.

**Change.** Build pairs only where the prefix is an authentic opening of at least a few hundred tokens, the preferred continuation is the source remainder, and the rejected continuation is a new sample from checkpoint 250. Drop pairs that fail a copy check or an entity-overlap check. Train a small DPO or ORPO stage from checkpoint 250. No Qwen rewrite.

**Cost.** One generation pass over a few hundred prefixes, then a short preference run. GPU time is dominated by generation, similar to the 90-minute validation passes already measured, plus a few hundred preference steps at short continuation lengths. Host RAM is easier if the continuation target is capped.

**Risks.** Semantic drift checks that use only entity overlap will accept a continuation that changes the argument and keeps the names. Copying the preferred span is the main failure. Needs the copy gate as a promotion blocker.

**Measure.** On held-out prefixes not in the pair file: entity fidelity to the prefix, October style on a title-only set (must not collapse), copy-gate failures, and a blind read of 24 continuations. Abandon if copy failures rise or title-only style regresses and prefix fidelity does not improve.

**Abandon if.** Fewer than a pre-registered count of pairs survive the gates. That was the right stop in `EXP-20261117-002`. Use it again.

## 5. Format-specific social adapter, only after topics exist

**Hypothesis.** Social quality is bad because one token-mean adapter spends 3.6% of its loss on posts whose prompts do not name the post. A separate social adapter with one visit per post and a checked topic can match social voice without disturbing the blog adapter.

**Mechanism.** Example-level social loss, no article in the window, inference routes by format. Blog stays checkpoint 250 until a blog experiment replaces it.

**Evidence for.** `EXP-20261117-005` made LinkedIn and X worse inside the joint mixture. `EXP-20261113-002` showed that rewording the generic prompt without changing targets does not create topics. Seed-43 LinkedIn length moved by +94 words on one shared instruction (`EXP-20261118-003`), which is not a topic result.

**Evidence against.** There may not be enough distinct, correctly labeled LinkedIn posts (admitted train pool 458 in the EXP-007 exposure file). Automatic labels were wrong often enough that the project froze them. A social adapter can memorize 458 posts and still fail a new topic.

**Already tested?** Joint upweighting was tested and confounded. A separate adapter was not.

**Change.** Do not train this next. First require a topic file with a fresh audit at least as strict as `EXP-20261115-005` (95/103 on that sample) and zero unresolved rows in the training file. Then one social-only LoRA, example-mean loss, one epoch, evaluated only on prompts whose topics differ.

**Cost.** Social sequences are short. A few hundred steps fit in well under the blog budget if the label gate is already passed. The expensive part is honest labeling, not GPU time.

**Risks.** Shipping two adapters and a router. Judging social style with a metric that was only diagnostic for LinkedIn and X (`ACTIVE_PERSONA_EVALUATOR.md`).

**Measure.** Per-topic style and perspective, unsupported specifics, and a human read. A win on sixteen copies of one prompt does not count.

**Abandon if.** The topic audit fails, or the social adapter's per-topic style is worse than checkpoint 250. Do not fold it back into a joint token-mean run.

## What was considered and ranked lower

Higher LoRA rank, a longer cosine on the same titles, and another raw-text merge. They do not aim at the invention problem, and the close cousins have already tied or lost. Inference bans on URLs (hypothesis H13) are worth doing as a product patch and are not a model improvement.
