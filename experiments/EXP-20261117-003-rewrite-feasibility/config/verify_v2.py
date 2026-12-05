"""Content checks that do not treat every capital letter as a name.

Hard failures are contradictions, dropped figures, or unfinished text.
Warnings are conservative and do not by themselves make a pair suitable.
"""
from __future__ import annotations

import re

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
SCALES = {
    "k": 1_000, "thousand": 1_000,
    "m": 1_000_000, "million": 1_000_000,
    "b": 1_000_000_000, "bn": 1_000_000_000, "billion": 1_000_000_000,
}
NAME_STOP = {
    "The", "This", "That", "These", "Those", "There", "Then", "When", "What",
    "With", "From", "Your", "Have", "They", "Just", "Some", "Most", "Many",
    "But", "And", "For", "Not", "You", "Our", "How", "Why", "Who", "Its",
    "However", "Additionally", "It", "If", "So", "Or", "In", "On", "At", "To",
    "Of", "As", "By", "An", "We", "My", "Do", "Did", "Is", "Are", "Was", "Be",
    "More", "Than", "Into", "Over", "After", "Before", "About", "Here", "Went",
    "Dear", "Will", "Can", "Now", "New", "Top", "One", "Two", "First",
}
NEGATION_RE = re.compile(r"\b(?:not|no|never|without|cannot|can't|don't|doesn't|didn't|isn't|aren't|won't)\b", re.I)
WORD_RE = re.compile(r"[a-z0-9']+")
SENTENCE_FINAL_RE = re.compile(r"[.!?…][\"'”’)\]]*$")
HANDLE_RE = re.compile(r"@\w+")
ACRONYM_RE = re.compile(r"\b[A-Z]{3,}\b")
NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}")
MONEY_RE = re.compile(
    r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(k|m|b|bn|thousand|million|billion)?",
    re.I,
)
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", re.I)
MULTIPLE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:x|times)\b", re.I)
YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
SCALED_RE = re.compile(
    r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(k|m|b|bn|thousand|million|billion)\b",
    re.I,
)
WORD_SCALED_RE = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)\s+(thousand|million|billion)\b",
    re.I,
)
COMMA_COUNT_RE = re.compile(r"\b(\d{1,3}(?:,\d{3})+)\b")
PLAIN_RE = re.compile(r"\b(\d+(?:\.\d+)?)\b")
WORD_PLAIN_RE = re.compile(r"\b(thirty|forty|fifty|sixty|seventy|eighty|ninety|twenty|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|zero|one|two|three|four|five|six|seven|eight|nine)\b", re.I)


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def _mask(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for index in range(start, end):
            chars[index] = " "
    return "".join(chars)


def quantities(text: str) -> dict[str, list[float]]:
    found = {"usd": [], "percent": [], "year": [], "multiple": [], "scaled": [], "small": []}
    spans: list[tuple[int, int]] = []

    def take(pattern: re.Pattern[str], kind: str, value_at: int = 1, scale_at: int | None = None) -> None:
        for match in pattern.finditer(text):
            if any(start <= match.start() < end for start, end in spans):
                continue
            scale = SCALES.get(match.group(scale_at).lower(), 1) if scale_at and match.group(scale_at) else 1
            raw = match.group(value_at)
            amount = WORD_NUMBERS.get(raw.lower(), _number(raw)) * scale
            found[kind].append(amount)
            spans.append(match.span())

    take(MONEY_RE, "usd", 1, 2)
    take(PERCENT_RE, "percent")
    take(MULTIPLE_RE, "multiple")
    take(YEAR_RE, "year")
    take(SCALED_RE, "scaled", 1, 2)
    take(WORD_SCALED_RE, "scaled", 1, 2)
    take(COMMA_COUNT_RE, "scaled")
    masked = _mask(text, spans)
    for match in PLAIN_RE.finditer(masked):
        found["small"].append(_number(match.group(1)))
    for match in WORD_PLAIN_RE.finditer(masked):
        found["small"].append(float(WORD_NUMBERS[match.group(1).lower()]))
    for key in found:
        found[key] = sorted(found[key])
    return found


def names(text: str) -> dict[str, list[str]]:
    pairs = []
    for line in (text or "").splitlines():
        tokens = re.findall(r"[A-Za-z][A-Za-z']*", line)
        if not tokens or not any(token[:1].islower() for token in tokens):
            continue
        for match in NAME_RE.finditer(line):
            parts = [part for part in match.group(0).split() if part not in NAME_STOP]
            if len(parts) >= 2:
                pairs.append(" ".join(parts[:2]))
    return {
        "names": sorted(set(pairs)),
        "acronyms": sorted(set(ACRONYM_RE.findall(text or ""))),
        "handles": sorted(set(HANDLE_RE.findall(text or ""))),
    }


def shared_run(left: str, right: str) -> int:
    source = WORD_RE.findall((left or "").lower())
    other = WORD_RE.findall((right or "").lower())
    best = 0
    for index, word in enumerate(source):
        for start, candidate in enumerate(other):
            if candidate != word:
                continue
            length = 0
            while (
                index + length < len(source)
                and start + length < len(other)
                and source[index + length] == other[start + length]
            ):
                length += 1
            best = max(best, length)
    return best


def _missing(left: list[float], right: list[float]) -> list[float]:
    pool = list(right)
    gone = []
    for value in left:
        if value in pool:
            pool.remove(value)
        else:
            gone.append(value)
    return gone


def sentence_final(text: str) -> bool:
    return bool(SENTENCE_FINAL_RE.search((text or "").strip()))


def assess(authentic: str, rewrite: str) -> dict:
    left_q = quantities(authentic)
    right_q = quantities(rewrite)
    left_n = names(authentic)
    right_n = names(rewrite)
    hard = []
    warnings = []
    for kind in ("usd", "percent", "year", "multiple", "scaled"):
        dropped = _missing(left_q[kind], right_q[kind])
        added = _missing(right_q[kind], left_q[kind])
        if dropped or added:
            hard.append(f"{kind}_changed")
    dropped_small = _missing(left_q["small"], right_q["small"])
    added_small = _missing(right_q["small"], left_q["small"])
    if dropped_small or added_small:
        warnings.append("small_number_changed")
    rewrite_words = set(WORD_RE.findall((rewrite or "").lower()))
    for name in left_n["names"]:
        parts = name.lower().split()
        if all(part not in rewrite_words for part in parts):
            hard.append("name_missing")
            break
        if any(part not in rewrite_words for part in parts):
            warnings.append("name_partial")
    for handle in left_n["handles"]:
        if handle not in (rewrite or ""):
            hard.append("handle_missing")
            break
    if any(token not in right_n["acronyms"] for token in left_n["acronyms"]):
        warnings.append("acronym_missing")
    ratio = len((rewrite or "").split()) / max(1, len((authentic or "").split()))
    run = shared_run(authentic, rewrite)
    if ratio < 0.67 or ratio > 1.5:
        hard.append("length")
    elif ratio < 0.8 or ratio > 1.25:
        warnings.append("length_band")
    if run >= 18:
        hard.append("copied_wording")
    elif run > 10:
        warnings.append("long_shared_run")
    if abs(len(NEGATION_RE.findall(rewrite or "")) - len(NEGATION_RE.findall(authentic or ""))) > 2:
        hard.append("negation")
    source_loose_end = bool(re.search(r"(?:https?://\S+|…)[\"'”’)\]]*$", (authentic or "").strip()))
    if not sentence_final(rewrite or "") and not source_loose_end:
        hard.append("unfinished")
    elif not sentence_final(rewrite or ""):
        warnings.append("source_style_ending")
    introduced = []
    for phrase in ("However", "Additionally"):
        if phrase in (rewrite or "") and phrase not in (authentic or ""):
            introduced.append(phrase)
    if re.search(r"(?:^|\n)\s*It is\b", rewrite or "") and not re.search(r"(?:^|\n)\s*It is\b", authentic or ""):
        introduced.append("It is")
    if introduced:
        warnings.append("connective:" + ",".join(introduced))
    if hard:
        label = "HARD_FAIL"
    elif warnings:
        label = "WARNING"
    else:
        label = "CONTENT_OK"
    return {
        "label": label,
        "hard": hard,
        "warnings": warnings,
        "word_ratio": round(ratio, 3),
        "shared_run": run,
        "quantities_authentic": left_q,
        "quantities_rewrite": right_q,
        "names_authentic": left_n["names"],
        "introduced_connectives": introduced,
    }
