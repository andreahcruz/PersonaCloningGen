"""completion-assessment.v2

Separates a stop, a broken sentence, a thin draft, a formatting leftover,
and a closing the author corpus actually uses. A final period is one
legitimate closing. It is not the definition of a finished piece.
"""
from __future__ import annotations

import re

EVALUATOR_VERSION = "completion-assessment.v2"

WORD_RE = re.compile(r"[A-Za-z0-9']+")
DANGLING = {
    "and", "or", "the", "a", "an", "to", "of", "for", "with", "but", "that",
    "which", "because", "if", "as", "at", "by", "from", "into", "than",
}
FLOORS = {
    "blog": 80,
    "dear_saastr": 40,
    "qa": 40,
    "opening": 40,
    "continuation": 40,
    "x": 8,
    "linkedin": 40,
}
CHAR_LIMITS = {"x": 280, "linkedin": 3000}
PAREN_NOTE = re.compile(
    r"\((?:note[:;]|an updated|updated|image|photo|chart|source|classic)[^)\n]{0,140}\)\s*$",
    re.I,
)
SIGNATURE = re.compile(
    r"(?:\b(?:ceo|founder|president|cro|cmo|cto|coo)\b|\|)",
    re.I,
)


def assess(
    medium: str,
    text: str,
    *,
    stop_reason: str = "unspecified",
    hit_ceiling: bool = False,
) -> dict:
    """Score one draft. ``stop_reason`` is eos, ceiling, other, or corpus."""
    key = (medium or "").strip().casefold()
    raw = text or ""
    stripped = raw.rstrip()
    words = WORD_RE.findall(stripped)
    closing = _closing(stripped)
    syntactic = _syntactic(stripped, closing)
    prior_closed = _prior_closed(stripped)
    reason = _substance_reason(key, words, closing, syntactic, hit_ceiling, prior_closed, len(stripped))
    substantive = reason == "ok"
    author_closing = closing in {"terminal", "parenthetical_note", "closed_quote", "balanced_paren"}
    artifact = closing in {"image_credit", "embed_line", "signature_or_title"}
    stopped = stop_reason in {"eos", "corpus"} and not hit_ceiling
    return {
        "evaluator": EVALUATOR_VERSION,
        "medium": key,
        "stop_reason": stop_reason,
        "hit_ceiling": bool(hit_ceiling),
        "words": len(words),
        "characters": len(stripped),
        "closing_class": closing,
        "syntactic": syntactic,
        "substantive_complete": substantive,
        "formatting_artifact": artifact and substantive,
        "legitimate_author_closing": author_closing and substantive,
        "natural_eos": stop_reason == "eos",
        "finished": substantive and stopped,
        "reason": "token_ceiling" if hit_ceiling else ("did_not_stop" if substantive and not stopped else reason),
    }


def _closing(text: str) -> str:
    if not text:
        return "empty"
    last = text.splitlines()[-1].strip()
    tokens = WORD_RE.findall(last)
    last_word = tokens[-1].casefold() if tokens else ""
    if last_word in DANGLING:
        return "dangling"
    if text.endswith((",", ";", "—", "–")) or text.endswith(" -"):
        return "mid_punctuation"
    if PAREN_NOTE.search(text) or (text.endswith(")") and any(mark in last.casefold() for mark in ("note", "classic", "updated", "image"))):
        return "parenthetical_note"
    if text.endswith(")") and text.count("(") <= text.count(")") and "(" in last:
        return "balanced_paren"
    if text.endswith(('"', "”", "’")) and _quote_closed(text):
        return "closed_quote"
    if text.endswith((".", "!", "?")):
        return "terminal"
    folded = last.casefold()
    if folded.startswith(("image ", "photo ")) or "shutterstock" in folded:
        return "image_credit"
    if "http" in folded or folded.startswith("pic.") or "t.co/" in folded:
        return "embed_line"
    if text.endswith(":"):
        return "colon_lead_in"
    if SIGNATURE.search(last) and len(tokens) <= 14:
        return "signature_or_title"
    if len(tokens) <= 8:
        return "short_unpunctuated"
    return "unpunctuated_prose"


def _quote_closed(text: str) -> bool:
    if text.count('"') % 2 == 1:
        return False
    if text.endswith("”") and text.count("“") < text.count("”"):
        return False
    if text.endswith("”"):
        return "“" in text or '"' in text
    if text.endswith("’"):
        return "‘" in text or "'" in text
    return True


def _syntactic(text: str, closing: str) -> str:
    if closing in {"empty", "dangling", "mid_punctuation"}:
        return closing
    if text.count("(") > text.count(")"):
        return "unclosed"
    if text.count("“") > text.count("”"):
        return "unclosed"
    if text.count('"') % 2 == 1 and not text.endswith(")"):
        return "unclosed"
    return "complete"


def _prior_closed(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    return lines[-2].endswith((".", "!", "?", ")", '"', "”", "’"))


def _substance_reason(
    medium: str,
    words: list[str],
    closing: str,
    syntactic: str,
    hit_ceiling: bool,
    prior_closed: bool,
    characters: int,
) -> str:
    if hit_ceiling:
        return "token_ceiling"
    if not words:
        return "empty"
    floor = FLOORS.get(medium, 40)
    if len(words) < floor:
        return "below_length_floor"
    limit = CHAR_LIMITS.get(medium)
    if limit is not None and characters > limit:
        return "over_platform_limit"
    if medium == "x" and closing in {"short_unpunctuated", "unpunctuated_prose"} and syntactic == "complete":
        return "ok"
    if syntactic != "complete":
        return syntactic
    if closing in {"terminal", "parenthetical_note", "closed_quote", "balanced_paren"}:
        return "ok"
    if closing in {"image_credit", "embed_line", "signature_or_title"} and prior_closed:
        return "ok"
    return closing
