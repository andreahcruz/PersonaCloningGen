# Development closeout

Decision: B. One targeted social-topic correction before the route is frozen for independent evaluation. The correction was not trained. No adapter was installed. WAVE-C-74 was not started. The DEC-046 pipeline file was reviewed and not replaced.

## What was measured

Pass 2 still hashes to `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. DPO step 735 was loaded at `f3495d989133f5303bf54f7dd396cb9e76d732bcc08cfc8278988ca15fe17c43` and was not installed.

Fifty-two saved confirmation and extra-seed social drafts were read before the model key was opened. The codes are one reading, not a model judge. Details are in `SOCIAL_SEMANTIC_TOPIC_AUDIT.md` and `SOCIAL_JOINT_SUCCESS_METRICS.csv`.

On the proposed social route, confirmation only:

- X, n=10. All 10 finished and all 10 were inside 280 characters. Four were direct, three partial, three neighboring. Joint success is 4/10 if direct is required and 7/10 if partial is accepted. The lexical score was 5/10.
- LinkedIn, n=10. Seven finished and nine were inside 3,000 characters. Eight were direct, one neighboring, one ambiguous. Joint success is 6/10 on both definitions. One direct draft was not finished. The lexical score was 8/10.

Across all 52 drafts, 26 were direct, 14 partial, 10 neighboring, 1 unrelated, and 1 ambiguous. The lexical check disagreed with the inclusive reading on 17 drafts. Pass 2's X drafts are often on the subject and still fail the joint gate because they are longer than 280 characters.

The misses on the proposed writer are angle substitutions. A frequent hiring prompt became a mis-hire title. The large-company buyer became an acquisition, on both adapters. Product-market fit became an anecdote or a recruiting line. A board-metrics prompt became a board-meeting post. One efficiency draft stopped after naming the question. Promotional SaaStr material is real and is not the main X failure: DPO confirmation X had none of the seven promotional drafts in the set of 52.

The direct template matches pass 2's training pack and DPO step 735's training pack on the probe instruction: 54 tokens, one beginning-of-sequence id. The historical closeout path adds a second beginning-of-sequence id. The tournament screen already showed that path put all four pass 2 X posts over 280 characters. No new tokenization generation was run. The proposed path stays the direct path that was evaluated. `INFERENCE_REPRODUCIBILITY_AUDIT.md` records the ids.

Twenty-one new generations compared chosen excerpts with cached fine-tuning-only drafts and cached automatic dense drafts. Three graph arms were not generated because the retention catalog hit is an OpenAI interview and the on-topic sentence was already the perspective arm. Output budgets stayed near 3,969 to 3,974 tokens. No new draft copied an eight-word window from its excerpt. `VERIFIED_CONTEXT_DIAGNOSTIC.csv` has the row-level reading.

## What the context test showed

Automatic retrieval is sometimes the wrong document. The stored style examples are a Hexy opening, a Quora URL, and an off-subject CTO anecdote. The retention dense note is a Monday.com case study, the PersonaRAG note is a retention formula, and the LightRAG line is an OpenAI interview. The embedded query had already been shortened, and the rewrite appends the same sales vocabulary to every query. That path is not the paper's PersonaRAG agent loop.

The founder dense note and the founder PersonaRAG note were on the subject. Unsuitable material does not explain that request.

Chosen excerpts did not fix the generator. The X drafts ignored them. A marketing example pulled a blog opening off the sales question. A founder blog told the reader to stop selling, against the supplied point. The LinkedIn draft that used the stay-in-sales point ran to 3,064 characters and was not finished. One retention LinkedIn draft left the sponsor frame, used the hiding point, finished, and stayed inside the limit. That is one cell. Fine-tuning only remains the practical default. A retrieval change is not the next experiment.

## The correction that is supported, and not run

More labeling is not supported. The hiring miss is on a frequent topic, and the buyer miss is an angle collision, not a missing keyword. The prompts were already specific. The generator prefers a neighboring essay, a title, or a stub.

The supported experiment is one preference update from DPO step 735. Chosen and rejected answers stay close in length. Rejected answers are the observed substitutions: the neighboring angle, the title with no answer, and an unrelated promotion. It does not relabel the 7,012 unanchored X posts. It does not call `train_coverage.py`. It does not use reserved text.

Acceptance, on a new development panel that is neither the confirmation set nor the reserved set: X stays inside 280 characters on at least 10 of 10, LinkedIn stays inside 3,000 on at least 9 of 10, and direct joint success is above 4/10 on X and above 6/10 on LinkedIn. If character compliance falls, reject the checkpoint. This closeout does not authorize that run.

## What is not claimed

QA is a different contract from Dear SaaStr and was not measured. Dear SaaStr, openings, and continuations remain two prompts each. Pass 2's closer Dear SaaStr and opening distances are finished-only means on one draft. Grounded persona writing is unsupported: base 5/7, and pass 2, interleaved step 3632, and DPO step 735 were 0/7. The base model is not a persona route.

The semantic codes are one reading. The preference update is a hypothesis about the next run, not a result. Nothing here says retrieval cannot help on some other excerpt. It did not help reliably on these six requests.

## Protocol

`FINAL_INDEPENDENT_EVALUATION_PLAN.md` freezes the comparison. Thirty reserved prompts per medium, paired across the base model, pass 2, and DPO step 735, plus ten automatic-dense comparisons per medium on the routed adapter. Score with v2. Read topic with the five codes. Report all-draft and finished-only style. Do not pool the 30-topic gold file or the Model F panels. Do not train on the reserved drafts and still call them untouched.
