# Pipeline cache contract

This is a versioning contract for later retrieval and evaluation work. It does not create a cache, and it does not read the 376 reserved evaluation families.

A cache hit is valid only when every field that applies to that artifact matches. A missing field is a miss. Do not reuse a result because the title text matches.

## Identity fields

| Artifact | Required identity |
|---|---|
| Embedding | embedding model, revision, corpus hash, document id, chunk span, chunk text hash |
| Dense retrieval | embedding identity, collection name, index version, query hash, top-k, filters, train-only boundary |
| LightRAG retrieval | store snapshot, query hash, mode, depth, top-k |
| Persona profile | profile path, profile hash, summarizer version |
| Format profile | spec path, spec hash, medium, renderer version |
| Constructed prompt | instruction text hash, chat-template roles, persona hash, format hash, retrieval identity, title |
| Generated response | prompt hash, adapter directory hash, base revision, decoding config hash, seed, output ceiling |
| Evaluation result | response hash, evaluator version, reference-profile hash, metric name |

The active adapter hash is `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`. The base revision is `f15c379fb32bb402fa06a7ae9aecb1febf4b79ec`.

## Leakage rules

- Development, confirmation, gold, the consumed 64-title panel, and the 376 reserved families are different evaluation families. A cache key includes the family id. A development hit cannot satisfy a reserved or gold request.
- Retrieval over train-owned text stays on the train side of the existing split. Do not add independent-panel bodies, reserved bodies, or gold text to a retrieval cache.
- Changing the adapter, seed, ceiling, temperature, top-p, or repetition penalty invalidates generated responses and the evaluations that depend on them.
- Historical 2,008-token evaluation files stay addressed by their original experiment ids. The operational config does not overwrite them.

## Invalidation

Store the identity beside the payload. Recompute when any required field differs. Do not delete historical experiment outputs to refresh a cache.
