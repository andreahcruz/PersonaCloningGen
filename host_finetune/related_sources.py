"""Optional related-source display.

Retrieval uses the existing train-only dense index. The result is a separate
reference list. It is never written into the Joint735 prompt, and it is not
labeled as support for a draft.
"""
from __future__ import annotations

import re
from functools import lru_cache

from host_finetune.train_only_index import DEFAULT_ASSIGNMENTS

DISCLAIMER = (
    "Related passages are retrieved independently for reference. "
    "They do not verify the generated draft, and factual claims may require independent verification."
)
NO_RELEVANT_SOURCE = "No relevant source is available for this request."
MIN_CONTENT_OVERLAP = 2
WORD = re.compile(r"[A-Za-z0-9$%']+")
STOP = {
    "the", "and", "for", "that", "with", "this", "from", "your", "you", "are", "was",
    "what", "when", "who", "how", "why", "about", "into", "than", "have", "has", "its",
    "would", "could", "should", "their", "they", "them", "just", "more", "most", "will",
    "blog", "post", "style", "jason", "lemkin", "write", "saastr", "this", "that",
}


def content_words(text: str) -> set[str]:
    """Same content-word rule as the EXP-20261204-004 retrieval overlap check."""
    return {word.casefold() for word in WORD.findall(text or "") if word.casefold() not in STOP and len(word) > 3}


def present_related_sources(request: str, hits: list[dict] | None, *, catalog: dict | None = None) -> dict:
    """Turn raw dense hits into a display record. Low-overlap hits are omitted."""
    query = (request or "").strip()
    asked = content_words(query)
    passages = []
    considered = 0
    for hit in hits or []:
        text = (hit.get("text") or hit.get("excerpt") or "").strip()
        if not text:
            continue
        considered += 1
        overlap = len(asked & content_words(text))
        if overlap < MIN_CONTENT_OVERLAP:
            continue
        passages.append(_passage(hit, text, overlap, catalog or {}))
    available = bool(passages)
    return {
        "enabled_behavior": "display_only",
        "injected_into_prompt": False,
        "supports_draft": False,
        "grounding_improvement_claimed": False,
        "citation_for_draft": False,
        "available": available,
        "message": None if available else NO_RELEVANT_SOURCE,
        "disclaimer": DISCLAIMER,
        "passages": passages,
        "considered": considered,
        "shown": len(passages),
        "collection": "lemkin_train_only",
    }


def apply_source_display(draft: str, enabled: bool, sources: dict | None) -> dict:
    """Show or hide an already retrieved list. The draft string is the same object."""
    shown = sources if enabled else None
    return {
        "draft": draft,
        "show_related_sources": bool(enabled),
        "related_sources": shown,
        "draft_changed": False,
    }


def retrieve_related_sources(request: str, *, retriever=None, catalog: dict | None = None) -> dict:
    """Look up passages for a request. This function does not generate text."""
    if retriever is None:
        hits = _live_dense_hits(request)
        if catalog is None:
            catalog = assignment_titles()
    else:
        hits = retriever(request)
    return present_related_sources(request, hits, catalog=catalog)


def _passage(hit: dict, text: str, overlap: int, catalog: dict) -> dict:
    source_id = str(hit.get("id") or hit.get("source_id") or hit.get("row_id") or "")
    row_id = hit.get("row_id")
    if row_id is None and source_id.startswith("train_"):
        suffix = source_id.split("_", 1)[1]
        if suffix.isdigit():
            row_id = int(suffix)
    extra = {}
    if row_id is not None:
        extra = catalog.get(row_id) or catalog.get(str(row_id)) or {}
    title = _first(hit, extra, "title", "base_title")
    link = _first(hit, extra, "link", "url")
    date = _first(hit, extra, "date", "published")
    return {
        "source_id": source_id,
        "row_id": row_id,
        "group_id": hit.get("group_id"),
        "medium": hit.get("medium"),
        "title": title,
        "title_status": "available" if title else "unavailable",
        "link": link,
        "link_status": "available" if link else "unavailable",
        "date": date,
        "date_status": "available" if date else "unavailable",
        "excerpt": text,
        "request_overlap": overlap,
        "label": "related passage",
        "citation_for_draft": False,
        "support_established": False,
    }


def _first(hit: dict, extra: dict, *keys: str) -> str | None:
    for source in (hit, extra, hit.get("metadata") or {}):
        for key in keys:
            value = source.get(key) if isinstance(source, dict) else None
            if value is None:
                continue
            text = str(value).strip()
            if text and text.casefold() not in {"unspecified", "none", "null"}:
                return text
    return None


@lru_cache(maxsize=1)
def assignment_titles() -> dict[int, dict]:
    """Titles from the train-only assignment file. Links and dates are not in that file."""
    path = DEFAULT_ASSIGNMENTS
    if not path.is_file():
        return {}
    import json

    catalog: dict[int, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "row_index" not in row:
                continue
            catalog[int(row["row_index"])] = {
                "title": row.get("base_title") or None,
                "source_file": row.get("source_file"),
                "source_line": row.get("source_line"),
            }
    return catalog


def _live_dense_hits(request: str) -> list[dict]:
    """Query ``lemkin_train_only``. The returned hits are not formatted as a prompt."""
    from host_finetune.demo_backend import _dense_retriever

    payload = _dense_retriever()(request, "blog")
    return list(payload.get("hits") or [])
