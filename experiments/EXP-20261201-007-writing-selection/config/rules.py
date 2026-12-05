"""Topic-overlap classes and grounded-figure checks. Does not train or generate."""
from __future__ import annotations

import re

WORD_RE = re.compile(r"[A-Za-z0-9']+")
FIGURE_RE = re.compile(
    r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|[mbk]))?|\b\d+(?:\.\d+)?%",
    re.I,
)
DATE_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b(?:\s+of)?\s+'?(\d{2,4})\b",
    re.I,
)


def words(text: str) -> list[str]:
    return [item.casefold() for item in WORD_RE.findall(text or "")]


def overlap_class(topic: str, output: str) -> str:
    """Classify topic wording against the authentic post.

    A topic of three to five words may repeat ordinary subject words.
    A verbatim run of six or more topic words is treated as a copied phrase.
    """
    topic_words = words(topic)
    if len(topic_words) < 2:
        return "no_meaningful_topic"
    if len(topic_words) > 16:
        return "too_specific"
    output_words = words(output)
    if len(output_words) < 8:
        return "insufficient_content"
    haystack = " ".join(output_words)
    phrase = " ".join(topic_words)
    if len(topic_words) >= 6 and phrase in haystack:
        return "distinctive_phrase"
    for size in range(min(len(topic_words), 12), 5, -1):
        for index in range(len(topic_words) - size + 1):
            if " ".join(topic_words[index:index + size]) in haystack:
                return "distinctive_span"
    if phrase in haystack:
        return "ordinary_phrase_overlap"
    for index in range(len(topic_words) - 4):
        if " ".join(topic_words[index:index + 5]) in haystack:
            return "ordinary_span_overlap"
    return "topical"


def old_reveals(topic: str, output: str) -> bool:
    """The EXP-20261201-006 filter. Kept here so the audit can replay it."""
    topic_words = words(topic)
    if len(topic_words) < 3:
        return False
    haystack = " ".join(words(output))
    if " ".join(topic_words) in haystack:
        return True
    if len(topic_words) < 5:
        return False
    for index in range(len(topic_words) - 4):
        if " ".join(topic_words[index:index + 5]) in haystack:
            return True
    return False


def keep_topic(topic: str, output: str, medium: str) -> tuple[bool, str]:
    label = overlap_class(topic, output)
    if medium == "linkedin" and len(words(output)) < 25:
        return False, "insufficient_content"
    if label in {"distinctive_phrase", "distinctive_span", "no_meaningful_topic", "too_specific", "insufficient_content"}:
        return False, label
    return True, label


def norm_figure(raw: str) -> str:
    text = raw.casefold().replace(",", "")
    text = text.replace("million", "m").replace("billion", "b").replace("thousand", "k")
    return re.sub(r"\s+", "", text)


def figures(text: str) -> list[str]:
    found = []
    seen = set()
    for match in FIGURE_RE.finditer(text or ""):
        key = norm_figure(match.group(0))
        if key in seen:
            continue
        seen.add(key)
        found.append(key)
    return found


def invented_figures(instruction: str, answer: str) -> list[str]:
    allowed = set(figures(instruction))
    return [item for item in figures(answer) if item not in allowed]


def date_covered(required: str, answer: str) -> bool:
    """True when the answer states the same month and year, including June '24."""
    required_match = DATE_RE.search(required or "")
    if required_match is None:
        return required.casefold() in (answer or "").casefold()
    month = required_match.group(1).casefold()[:3]
    year = required_match.group(2)
    full_year = year if len(year) == 4 else f"20{year}"
    short_year = full_year[-2:]
    for match in DATE_RE.finditer(answer or ""):
        if match.group(1).casefold()[:3] != month:
            continue
        found = match.group(2)
        found_full = found if len(found) == 4 else f"20{found}"
        if found_full == full_year or found == short_year:
            return True
    return False
