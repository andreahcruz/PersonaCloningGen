# Ontology RAG observation extension

This candidate adds `observes` to the four existing `author_claim.v1` relationship
types (`has_metric`, `has_role`, `recommends`, `discourages`). Historical claims,
reviews, and releases retain their original contract. New claims use extraction
protocol `ontology-extraction.v11`, validator `ontology-automation.v11`, and
publication policy `ontology-contract-auto.v5`.

`observes` represents a factual statement in Jason Lemkin's article narration.
It does **not** mean that Lemkin recommends the behavior described. The
extractor records a named subject, object, speaker, exact quotation, any
verbatim conditions and time, and numerical bindings when present. A source
hash mismatch, ambiguous quotation, missing condition, unsupported number,
advice mislabeled as observation, or uncertain semantic check prevents
automatic eligibility. The release records failed and uncertain candidates;
passing the checks is labeled `automatically_checked`, never `human_approved`.

At request time the unchanged Chroma v2 passage collection is searched first.
Only eligible claims bound to a retrieved passage can reach Relabel; a related
claim elsewhere in the article is shown as document-level context, not direct
support. A separate bounded topic-fit screen may reject an otherwise valid
claim that does not address the question. Refusal does not call the writer.

This extension improves representational coverage, not factual guarantees.
The full 21,193-passage index is not an automatically verified claim library;
only the versioned, separately published DuckDB/JSON evidence release is.
