"""Compact medium-conditioned persona guidance.

The assembled string is one prompt block. Voice, format, perspective, and the
measured evidence stay separate fields. Perspective is empty unless the caller
passes a sourced note. Measured counts stay in ``evidence`` and are not copied
into the prompt.
"""
from __future__ import annotations

import re

MEDIUMS = ("blog", "dear_saastr", "qa", "opening", "continuation", "x", "linkedin")
PLATFORM_CHAR_LIMITS = {"x": 280, "linkedin": 3000}
DANGLING = {"and", "or", "the", "a", "an", "to", "of", "for", "with", "but", "that"}
WORD_RE = re.compile(r"[A-Za-z0-9']+")

_VOICE = {
    "blog": "Direct SaaS operator voice: address the reader, use contractions, and state the exception instead of a slogan.",
    "dear_saastr": "Answer the founder directly, in the second person, the way a Dear SaaStr reply does.",
    "qa": "Answer the question in a direct SaaS voice and keep the question visible.",
    "opening": "Direct SaaS operator voice in the opening section only.",
    "continuation": "Keep the same direct SaaS voice as the supplied section.",
    "x": "One sharp SaaS observation in Jason Lemkin's short X voice.",
    "linkedin": "Direct SaaS operator voice at LinkedIn length, not a blog and not a one-line post.",
}
_FORMAT = {
    "blog": "Write a long post in short paragraphs. Headings are unusual. A list is occasional, not required. Most posts do not open on a question. Stop at a natural ending. Do not add a heading template.",
    "dear_saastr": "Open from the founder's question. This form is shorter than a conventional blog. Do not add a heading template.",
    "qa": "Question-and-answer article. Do not add a heading template.",
    "opening": "Write only the opening section, a few hundred words, and end that section cleanly.",
    "continuation": "Continue from the supplied ending. Do not restart the article and do not repeat that ending as a new opening.",
    "x": "One or two sentences. No headings, no list, and no thread. Do not exceed 280 characters. Finish the thought.",
    "linkedin": "A complete mid-length post. Headings and bullet lists are uncommon. Do not exceed 3000 characters. Finish the post.",
}
_EVIDENCE = {
    "blog": {"profile": "train_blog_conventional", "n": 1419, "words_p50": 781, "heading_share": 0.0063, "list_share": 0.2502, "opening_question_share": 0.0733},
    "dear_saastr": {"profile": "train_blog_dear_saastr", "n": 159, "words_p50": 468, "opening_question_share": 0.8868, "heading_share": 0.0126},
    "qa": {"profile": "train_blog_qa", "n": 22, "words_p50": 385.5, "opening_question_share": 0.8636, "heading_share": 0.0},
    "opening": {"profile": "train_blog_opening", "n": 800, "words_p50": 208, "terminal_punctuation_share": 1.0},
    "continuation": {"profile": "train_blog_continuation", "n": 600, "words_p50": 509, "list_share": 0.2667},
    "x": {"profile": "train_x", "n": 700, "words_p50": 21, "characters_p50": 127, "over_280_share": 0.0471, "heading_share": 0.0},
    "linkedin": {"profile": "train_linkedin", "n": 300, "words_p50": 133, "characters_p50": 697, "heading_share": 0.0, "list_share": 0.0},
}
_SOURCE = "research_campaign/MEDIUM_PROFILES.json"


def profile_fields(medium: str) -> dict:
    key = _check(medium)
    return {
        "medium": key,
        "voice": _VOICE[key],
        "format": _FORMAT[key],
        "perspective": "",
        "evidence": dict(_EVIDENCE[key]),
        "provenance": f"{_SOURCE}#{_EVIDENCE[key]['profile']}",
        "platform_char_limit": PLATFORM_CHAR_LIMITS.get(key),
    }


def assemble(
    medium: str,
    *,
    enabled: bool = True,
    style: bool = True,
    format_guidance: bool = True,
    perspective: str | None = None,
) -> str:
    """One block. Empty when guidance is switched off or every part is omitted."""
    fields = profile_fields(medium)
    if not enabled:
        return ""
    parts: list[str] = []
    if style and fields["voice"]:
        parts.append(fields["voice"])
    if format_guidance and fields["format"]:
        parts.append(fields["format"])
    note = " ".join((perspective or "").split())
    if note:
        sentence = f"Supplied position for this subject: {note}"
        if sentence not in parts and note not in " ".join(parts):
            parts.append(sentence)
    seen: list[str] = []
    for part in parts:
        if part not in seen:
            seen.append(part)
    return "\n".join(seen)


def validate_output(medium: str, text: str, *, hit_ceiling: bool = False) -> dict:
    key = _check(medium)
    raw = text or ""
    words = WORD_RE.findall(raw)
    last = words[-1].casefold() if words else ""
    terminal = bool(raw.rstrip().endswith((".", "!", "?")))
    limit = PLATFORM_CHAR_LIMITS.get(key)
    over = bool(limit is not None and len(raw) > limit)
    dangling = last in DANGLING
    if key == "x":
        complete = len(words) >= 8 and not over and not hit_ceiling and not dangling
    elif key == "linkedin":
        complete = len(words) >= 40 and not over and not hit_ceiling and not dangling
    elif key == "opening":
        complete = len(words) >= 40 and not hit_ceiling and not dangling
    else:
        complete = len(words) >= 80 and not hit_ceiling and not dangling
    return {
        "medium": key,
        "characters": len(raw),
        "words": len(words),
        "over_platform_limit": over,
        "hit_ceiling": hit_ceiling,
        "dangling_ending": dangling,
        "terminal_punctuation": terminal,
        "complete": complete,
    }


def _check(medium: str) -> str:
    key = (medium or "").strip().casefold()
    if key not in MEDIUMS:
        raise ValueError(f"unsupported medium: {medium}")
    return key
