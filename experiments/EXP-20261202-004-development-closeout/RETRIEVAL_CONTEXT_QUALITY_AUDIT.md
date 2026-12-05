# Retrieval and style-example quality

This audit uses the excerpts already stored by EXP-20261202-003. Nothing was retrieved again. The run is the rewrite-and-rerank path in `persona_pipeline/jobs/persona_rag.py` as called by the tournament. It is not the research paper's PersonaRAG agent loop. There is no agent planning step, no tool loop, and no separate persona collection query. Both the dense arm and the PersonaRAG arm query `lemkin_train_only` with `nomic-embed-text`.

The mapped profile is `config/persona_profile_mapped.json` in the tournament experiment, hash `f6ff87bccbc75905d9bb901177b31624e023530c0225b75be06e9b74d5948c70`. It is built from `data/persona_profile.json`. `core_topics` is the first eight favorite-theme words. `characteristic_words` is the top content-word list. The shipped file `persona_pipeline/data/persona_profile_lemkin.json` is not present. The alignment score is the fraction of those common words that appear in the chunk.

## What the style examples are

The stored examples in `experiments/EXP-20261201-007-writing-selection/raw/style_examples.json` are one medium-matched persona row each. They were not embedding-ranked.

- Blog. A Hexy/AI office tweet, then the opening "What nobody tells you about building an AI-first team." That is an opening about an AI-first team. It is not a usable demonstration of a finished conventional blog, and it is not on the sales or retention requests that were tested.
- X. "Answer by @jasonlk to How do I survive in already crowded market… http://qr.ae/4qN9D". This is a Quora URL fragment, not a post a model can imitate.
- LinkedIn. A CTO and co-founder anecdote: the CTO was not the best engineer, and the needed engineer appeared the next week. The medium is right. The subject is not the requested subject.

A relevant article opening would still be a weak example for a complete blog. These three examples are weaker than that. They are unsuitable style demonstrations.

## What automatic retrieval returned

Founder request: how long a founder should keep selling before hiring a VP of Sales. The retrieval query used for search was the shortened phrase "founder-led sales," not the full question.

- Dense, `train_11459`. On the subject. It says a founder has to sell and that customers like talking to the CEO. The excerpt starts mid-list at "2. On acquiring customers consistently." It is relevant and it is a fragment.
- PersonaRAG, `train_5921`. On the subject. It is a Dear SaaStr answer whose first point is "You Never Get to Leave Sales." That is a different medium from a conventional blog, and it is close to the requested answer. The rewrite-and-rerank path did find a relevant note here.
- LightRAG, `gd_13748852582b62cb8d40e795`. A train blog, group not in the frozen development or confirmation groups. The first 90 words are about getting the first VP of Sales hire right. Relevant. The catalog match is a case-insensitive substring of the whole JSON line, so this hit is not a graph traversal.

Retention request: keeping customers after the first renewal. The search phrase was "customer retention."

- Dense, `train_4161`. A Monday.com net-retention case study, with someone else's customer counts. It is about retention in general. It is not Lemkin's account of the first renewal, and it is not an author perspective.
- PersonaRAG, `train_4613`. A Dear SaaStr formula for calculating gross dollar retention. The topic word matches. The requested writing task does not. Query rewriting and vocabulary reranking preferred a metric definition.
- LightRAG, `gd_04053f899537a50f399f23eb`. An interview with OpenAI's customer-success lead about an AI playbook. Train-owned and not a frozen group. It is a third-party speaker, a different medium from the request once it is pasted as a note, and it is not about the first renewal. The substring matcher selected it because the line contains the query words.

The same pattern appears on the confirmation queries already stored in `metrics/architecture_context.json`. One SaaS-pricing dense hit was only 16 words. Enterprise, hiring, and sales-leadership queries each appended the same generic vocabulary.

## What the rewrite does

`rewrite_query` keeps the incoming string and appends "in the context of" the first four mapped core topics, then "Key vocabulary" and the first fifteen characteristic words. On this profile those words are sales, companies, revenue, growth, and the same surrounding list every time.

The tournament had already replaced the full instruction with a short retrieval query before that append. "How long a founder should keep selling before hiring a VP of Sales" became "founder-led sales." "Keeping customers after the first renewal" became "customer retention." The rewrite then added the same sales vocabulary to both. The distinctive part of the question, the duration and the first renewal, is not in the string that was embedded.

The rewrite does not delete words from the short query. It dilutes that query with generic sales language. Combined with the earlier shortening, the embedded text is no longer the requested question.

## Eligibility and the other failure modes

The inspected graph documents are train-split and their group ids are outside the 48 frozen development and confirmation groups. Provenance for those notes is recorded in the catalog. The dense ids are train-index ids. This audit did not re-open the reserved sets.

Contradictory or shifted positions are present in the retention stack: a third-party NRR case study, a formula, and an OpenAI interview do not state one author position about the first renewal. The founder stack is more consistent, and the Dear SaaStr note states a stronger version of the answer than the prompt should have needed.

Redundancy is high. The three founder arms store three different passages, but every confirmation rewrite ends in the same vocabulary list. The retention dense and graph notes are both "retention" in the broad sense and neither answers the request.

## What this does and does not explain

Some stored failures are the material. The style examples are unsuitable. The retention dense, PersonaRAG, and LightRAG notes are the wrong document, the wrong task, or another speaker. The query that was embedded dropped the specific angle and then added generic sales words.

Some stored failures are not the material. On the founder request, dense retrieval and the rewrite-and-rerank note were both about the founder staying in sales. The earlier tournament still did not show a gain for that context over the adapter alone, once completion, platform limits, and the reading were counted. Unsuitable excerpts explain the retention arm. They do not explain every founder result.

The verified-context diagnostic is the separate test of whether a chosen, relevant excerpt changes the draft. It is not an automatic retrieval system. The result is in `VERIFIED_CONTEXT_DIAGNOSTIC.csv`. Chosen excerpts did not produce a reliable gain. The X drafts did not use them. One LinkedIn draft used a supplied point and finished. The founder LinkedIn draft that used the stay-in-sales point exceeded 3,000 characters. A marketing style example pulled a blog opening off the sales question. Fine-tuning only remains the practical default.
