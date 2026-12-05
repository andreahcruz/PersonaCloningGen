# PersonaRAG configuration audit

The shipped profile path does not exist:

`persona_pipeline/data/persona_profile_lemkin.json`

`persona_pipeline/jobs/persona_rag.py` expects `core_topics` and `style.characteristic_words`. The file that does exist, `data/persona_profile.json`, has `favorite_framing`, `favorite_themes`, `meta`, `structure_patterns`, and `vocabulary_tendencies`. It has neither expected field. The historical production configuration was not changed.

This experiment writes an explicit shim at `config/persona_profile_mapped.json`. It copies the first eight entries of `favorite_themes.top_content_words_and_bigrams` into `core_topics` and copies `vocabulary_tendencies.top_50_content_words` into `style.characteristic_words`. Those entries are frequent words such as "sales", "companies", "revenue", and "growth". They are not a topic inventory. The source hash is recorded in the shim. The shim is not a semantic equivalent of a profile built by `build_persona_profile.py`.

`rewrite_query` appends up to four of those words and fifteen characteristic words. On the request "where AI actually helps a sales team" the mapped rewrite becomes a generic sales-and-revenue query. The same function with the empty expected schema appends an empty context clause. `persona_alignment_score` is the share of the characteristic-word list that appears in a chunk. Because the list contains very common words, the score is a weak vocabulary overlap, not evidence that the chunk carries the author's position.

The code does not run the planning, memory, or multi-step loop described in Zerhoudi and Granitzer's PersonaRAG paper. This experiment does not query the `lemkin_persona` collection. Retrieval for the architecture comparison uses `lemkin_train_only`, with frozen development and confirmation group ids excluded, and then applies this rewrite and rerank only as a way to choose an excerpt.

LightRAG remains an inference-only catalog lookup. No training row in the coverage or interleaved curricula was a LightRAG target. A useful future curriculum would pair an eligible train-owned graph note with the author's own continuation and would keep the note out of the loss, but that curriculum is not built or trained here.

## What the tournament measured

The architecture stage queried `lemkin_train_only` with `nomic-embed-text` on CPU and did not query `lemkin_persona`. Frozen development and confirmation group ids were excluded. Dense and PersonaRAG selected different 90-word excerpts on the founder and retention subjects (`same_dense_and_persona_text` is false). The rewritten query on every subject appended the same frequent words: sales, companies, revenue, growth, and the rest of the characteristic-word list. That is the shim, not a subject-specific profile.

No architecture draft shared an 8-word window with its retrieved excerpt. PersonaRAG did not beat fine-tuning only once completion, platform length, topic, and the qualitative reading are counted together. On the pass 2 founder X post, the full stack finished inside 280 characters and gained a lexical topic hit by telling the founder to hire a VP of Sales now. The fine-tuning-only draft on the same seed said to wait until roughly $2 million. The closer topic flag is not an author-perspective improvement. The SaaS-pricing dense excerpt used in the later confirmation was 16 words because no longer eligible hit was returned. The other confirmation subjects had 75- to 90-word dense excerpts, and guidance plus dense was still farther from the blog profile than fine-tuning only.
