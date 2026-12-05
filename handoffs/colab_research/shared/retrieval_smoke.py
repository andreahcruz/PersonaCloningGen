"""Stdlib lexical retrieval smoke test.

This is a wiring check. It is not dense RAG, PersonaRAG, RAGs to Style,
LightRAG, or ontology retrieval.
"""

from __future__ import annotations

import re


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 2}


def rank_synthetic(query: str, documents: list[dict], k: int = 2) -> list[dict]:
    query_tokens = _tokens(query)
    scored = []
    for document in documents:
        overlap = query_tokens & _tokens(document["text"])
        scored.append({"id": document["id"], "overlap": len(overlap)})
    scored.sort(key=lambda row: (-row["overlap"], row["id"]))
    return scored[:k]
