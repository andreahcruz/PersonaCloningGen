# Dataset and conditioning audit

Review date: 2026-11-18. Question: are we teaching Jason Lemkin's reasoning, or teaching the model to reconstruct an article from a prompt that does not contain the article's facts?

## How a training example is built

Verified. `experiments/EXP-20261111-006-multitask-full-document/config/prepare.py` sets the topic to the publication title for blogs and to a generic fallback for social posts. `host_finetune/sft_chunk_utils.py` `instruction_for` renders:

`Write {medium} in the style of Jason Lemkin about: {topic}`

Openings and continuations use `host_finetune/relabel_continuations.py` `render_instruction`. An opening asks for only the opening section of a blog about the title. A continuation quotes at most 280 characters of the previous section ending and asks the model to continue. The assistant target is an exact source span. The title is not a summary of the body. The continuation quote is a short tail, not a brief of the remaining facts.

`prepare.py` drops a row when a 12-word span of the instruction also occurs in the body. That blocks title leakage of a long copied sentence. It does not put the article's claims into the prompt.

Social fallbacks, recorded in `docs/research_audit/RECOMMENDED_ROADMAP.md` and reconfirmed by `experiments/EXP-20261118-003-seed-reproduction/MULTIFORMAT_VALIDATION.md`:

- X: `a sharp SaaS observation`
- LinkedIn: `a SaaS founder takeaway`

`EXP-20261113-002` replaced those with format-only instructions and left the assistant text byte-identical. The generic LinkedIn answer still opened with the EchoSign story. Removing the placeholder did not create a topic.

## Title-to-article is a reconstruction objective

Verified mechanism. Strong hypothesis about the behavioral consequence.

For a conventional essay, the user turn is a headline. The assistant turn is the full cleaned article: anecdotes, companies, numbers, embedded tweets, and often a promotional tail. Cross-entropy rewards any token the headline does not determine. The tokens that identify the author and the tokens that are one-off facts are in the same loss.

`experiments/EXP-20261117-008-heldout-blog-eval/FABRICATED_CITATION_AUDIT.md` scores checkpoint 250 and the all-blog adapter on 80 titles that were not in either training manifest. Generated `t.co` and tweet strings are missing from the prompted article. The authentic sources do contain some embeds; the generated strings are not copies of those embeds. Both adapters invent citation-shaped text. `experiments/EXP-20261118-001-controlled-blog-sft/VALIDATION_RESULTS.md` records a rise in Dear SaaStr source 8-gram copies at step 215 (+1.5 drafts, interval above zero) and no reliable style win. More complete-article updates increased overlap with the prompted source's distinctive phrases on the question-answer stratum, which is the stratum where the title already contains a question.

Dear SaaStr and conventional essays are not the same task. `EXP-20261118-001/CORRECTED_BLOG_SOURCE_CENSUS.md` counts complete-article supervised tokens as 2,083,640 conventional and 159,319 Dear SaaStr. A Dear SaaStr title is often the reader's question, so the conditional "answer this" is closer to a real instruction. A conventional title does not determine the anecdote or the figures. The training mix spends about 93% of complete-article tokens on the harder, more fact-inventing case (2,083,640 / (2,083,640+159,319)).

This was not tested as a hypothesis. Every instruct SFT that kept checkpoint 250's prompt family used the publication title or the generic social line. Raw-text runs removed the title entirely and also removed the chat objective (`EXP-20261116-001`). Those are different experiments.

## What a better condition would be, without synthetic articles

Recommendation, grounded in the gap above.

The target can stay the authentic article. The prompt has to carry the facts the loss should not treat as style. A deterministic extractive brief can do that: numeric strings and a capped set of proper names taken from the target, listed as allowed facts, not pasted as sentences. No second model has to rewrite the prose. At inference, a user who supplies facts gets a voice render; a user who supplies only a title should be scored separately, because that is the setting in which invention is undefined rather than wrong.

Risk: if the brief is a large verbatim span, the loss becomes copying. The brief has to be lossy (tokens, not sentences). Risk: a model trained only with briefs may wait for a brief and get worse on title-only prompts. That split is measurable and is the proposed next experiment.

Training on all eligible authentic text does not fix this. `EXP-20261117-006` trained 2,721 blogs. `EXP-20261117-008` found no reliable style or perspective gain on held-out titles, and citation artifacts remained. More unconditioned articles add more facts to memorize, not a signal that distinguishes voice from fact.

## Authorship and source family

Verified limits, already disclosed by the project.

`EXP-20261111-007` notes: known collaborations and explicit third-party bylines are excluded; ordinary blogs without a byline stay in under a user-attested policy and are not authorship certificates. Five session-roundup titles were later removed from the admitted pool (`EXP-20261118-001` census). `EXP-20261116-001` excluded `blog:2126`, `blog:2998`, `blog:2409`, `blog:3055`, and `blog:3356` as session lists. That exclusion is real and narrow.

Near-duplicate control exists at exact normalized equality and hashed trigram cosine 0.80 (`prepare.py` limitations; `EXP-20261118-001` dropped 23 train pairs at that threshold and found zero train-versus-validation hits). Paraphrase leakage can pass. `EXP-20261114-001` found two exact duplicate pairs and five shared openings inside train blogs, and called that not a widespread duplicate problem. I agree with that narrow claim. I do not treat it as evidence the corpus is a clean set of independent essays.

## Boilerplate, repeats, and the autobiographical prior

Verified.

EchoSign or Adobe Sign occurs in 90 source documents and 171 of the 4,000 checkpoint-250 visits, 186,334 supervised tokens, 6.2% of trained tokens. Eighty-two of those visits are complete articles (`EXP-20261114-001`). "So I had" itself is rare in the targets (4 documents, 0.14% of tokens). The base model and the relabel adapter do not open the generic LinkedIn prompt that way. Checkpoint 250 does, on the repeated generic prompt and on 4 of 6 distinct LinkedIn topics in that audit.

`EXP-20261114-002` removed EchoSign and Adobe Sign from the auxiliary visits only and kept all 1,600 complete articles. The generic answers still began "So I had." Opening perspective moved away from the author (interval excluded zero). The complete articles are sufficient to teach the autobiographical opening. The complement, holding out those 82 articles, was named and not run.

723 blogs end on non-sentence tails, and 144 carry a related-link marker near the end (`EXP-20261114-001`). That is a direct path from "authentic data" to "the model emits links." It does not require a bug in the loss.

## Social labels and format proportions

Verified. The checkpoint-250 social rows are not topic-conditioned. Later labeling (`EXP-20261115-004` through `EXP-20261115-007`, then `EXP-20261117-005`) produced automatic topics with an explicit error rate: in the 23-accept audit, 4 topics were unsafe; the 250-row repair batch ended 169 accept, 23 reject, 58 abstain, and no row was human-approved. `EXP-20261117-005` then trained 1,319 added social posts. Blog tokens were still 95.2%. LinkedIn style distance versus checkpoint 250 was +0.442 and X was +0.221. The labels were not the only change (step count and schedule also changed). They are also not known to be good enough to carry a social adapter.

Visit balance is not gradient balance. One thousand short posts are 3.6% of the token-mean loss. A social behavior that appears strongly at inference (stock anecdote, early stop when social weight rises) is coming from a small token share plus the underspecified prompt, not from social posts dominating Adam.

## Openings and continuations

Verified construction. One opening and one continuation per eligible blog, cut on sentence boundaries, including single newlines (`EXP-20261111-007` notes). The continuation's quoted context is the end of the opening, up to 280 characters, then shortened further if the chat string would exceed the context (`fit_instruction`). The target of a continuation is the remainder of the article, which still contains facts that the 280-character quote does not state. Continuation training reduces the invention pressure relative to title-only generation. It does not remove it.

`EXP-20261115-001` trained complete documents without openings or continuations. Paired style distance versus checkpoint 250 was +0.057 with interval [+0.023, +0.093]. Dropping the auxiliary tasks hurt the surface metric. That run also changed token count, step count, and horizon. It is evidence that the auxiliary tasks are not useless to the current metric. It is not evidence that title-only full articles are the right primary task.

## All eligible data versus a selected subset

Evidence against "use everything":

- Full-corpus blog SFT did not win held-out style or perspective (`EXP-20261117-008`).
- Adding accepted social posts made LinkedIn and X worse (`EXP-20261117-005`).
- Citation tails and session-adjacent promotional text are inside "eligible" blogs (`EXP-20261114-001`).

Evidence against "the current subset is a curated optimum":

- The 1,600-article cap left 42 eligible train blogs out (`EXP-20261114-001`). Later train-only runs used 1,829 blogs (`EXP-20261118-001`) and still tied checkpoint 250.
- Social rows were capped and generically prompted. That is a sampling decision, not a quality filter on the prose.
- No run has trained conventional essays under a fact-bearing prompt and Dear SaaStr under the question, as separate conditions.

Recommendation. Keep authentic targets. Stop treating a headline as a sufficient condition for a whole article. Prefer a subset that has a real condition (a question, a continuation prefix, or an extractive fact list) over a larger subset of title-to-article pairs. Do not drop EchoSign articles merely to chase the October score; do test whether they are necessary for the stock opening, because that test was specified and not run.
