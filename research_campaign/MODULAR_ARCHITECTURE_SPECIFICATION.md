# Modular checks that were run

Pass 2 stays the writing model. The base instruction model is the only checkpoint in the ladder that repeated a changed ARR. The checks below ask whether those two roles can be combined without another training run. Each check is one draft.

| Check | What was varied |
|---|---|
| A. Base plus a voice instruction | System line asking for short SaaStr sentences, then the $6.4 million blog request |
| B. Plan, then pass 2 | The user message lists the two required facts and forbids any other dollar amount |
| C. Pass 2 draft, then base edit | The editor is told to keep the sentences, insert the two facts, and delete other dollar amounts |
| E. Forced first sentence | Pass 2 is told the first sentence must be exactly "Vesper Lane has $6.4 million ARR." |
| D. Shorten | Pass 2 is told to rewrite its own founder post in under 280 characters |

No retrieval index was rebuilt. Vesper Lane is not a corpus entity, so a LightRAG or dense query cannot contain the supplied ARR. The pasted-fact results are the utilization test. Dense retrieval and LightRAG stay available for requests whose evidence is actually in the train index.
