"""Cut only an unfinished fragment from a token-capped draft.

EOS outputs are returned unchanged. The original text is never rewritten
except by deleting the unfinished tail. A URL, abbreviation, decimal,
heading marker, or hashtag is not a sentence boundary.
"""
from __future__ import annotations

import re

from host_finetune.relabel_continuations import HEADING_RE, sentence_final

TERMINATORS = set(".!?…")
ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "inc", "ltd", "jr", "sr", "vs", "etc",
    "eg", "ie", "st", "fig", "gen", "sen", "rep", "ave", "no", "vol", "jan",
    "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}
URL_RE = re.compile(
    r"https?://\S+|www\.\S+|\b[\w.-]+\.(?:com|ly|io|ai|co|net|org|edu)\b\S*",
    re.IGNORECASE,
)
HASHTAG_LINE_RE = re.compile(r"^(?:#\w+\s*)+$")
MIN_KEEP_RATIO = 0.5


def _spans(text: str) -> list[tuple[int, int]]:
    spans = [match.span() for match in URL_RE.finditer(text)]
    spans.extend(match.span() for match in re.finditer(r"\d\.\d", text))
    return spans


def _inside(index: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= index < end for start, end in spans)


def _line_bounds(text: str, index: int) -> tuple[int, int]:
    start = text.rfind("\n", 0, index) + 1
    end = text.find("\n", index)
    if end < 0:
        end = len(text)
    return start, end


def _token_before(text: str, index: int) -> str:
    cursor = index
    while cursor > 0 and text[cursor - 1].isalpha():
        cursor -= 1
    return text[cursor:index]


def _boundary_at(text: str, index: int, spans: list[tuple[int, int]]) -> bool:
    if text[index] not in TERMINATORS or _inside(index, spans):
        return False
    token = _token_before(text, index)
    if token.isdigit() or len(token) == 1 or token.lower().rstrip(".") in ABBREVIATIONS:
        return False
    start, end = _line_bounds(text, index)
    line = text[start:end].strip()
    if HASHTAG_LINE_RE.match(line) or HEADING_RE.match(line):
        return False
    return True


def last_sentence_end(text: str) -> int | None:
    spans = _spans(text)
    found = None
    for index, char in enumerate(text):
        if char in TERMINATORS and _boundary_at(text, index, spans):
            found = index
    if found is None:
        return None
    end = found + 1
    while end < len(text) and text[end] in "\"'”’)]":
        end += 1
    return end


def plausible_ending(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped or not sentence_final(stripped):
        return False
    last = stripped.splitlines()[-1].strip()
    if HASHTAG_LINE_RE.match(last) or HEADING_RE.match(last) or URL_RE.fullmatch(last):
        return False
    return len(stripped.split()) >= 8


def trim_unfinished(text: str, stop_reason: str) -> dict:
    original = text or ""
    if stop_reason == "eos":
        return {
            "text": original,
            "trimmed": False,
            "reason": "eos_unchanged",
            "kept_ratio": 1.0,
            "plausible_ending": plausible_ending(original),
        }
    if sentence_final(original):
        return {
            "text": original,
            "trimmed": False,
            "reason": "already_sentence_final",
            "kept_ratio": 1.0,
            "plausible_ending": plausible_ending(original),
        }
    end = last_sentence_end(original)
    if end is None:
        return {
            "text": original,
            "trimmed": False,
            "reason": "no_sentence_boundary",
            "kept_ratio": 1.0,
            "plausible_ending": False,
        }
    kept = original[:end].rstrip()
    ratio = len(kept) / max(1, len(original.strip()))
    if ratio < MIN_KEEP_RATIO:
        return {
            "text": original,
            "trimmed": False,
            "reason": "would_remove_most_of_the_response",
            "kept_ratio": round(ratio, 3),
            "plausible_ending": False,
        }
    return {
        "text": kept,
        "trimmed": True,
        "reason": "removed_unfinished_fragment",
        "kept_ratio": round(ratio, 3),
        "plausible_ending": plausible_ending(kept),
    }
