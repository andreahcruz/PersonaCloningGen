"""Checks that do not call a model.

These add content-type and answer-copy filters on top of content-class-v1.1.
They do not special-case document ids.
"""
from __future__ import annotations

import re

WORD = re.compile(r"[a-z0-9$%]+(?:'[a-z]+)?", re.I)
QUOTE_SPAN = re.compile(r'["“][^"”]{20,}["”]', re.S)
URL = re.compile(r"https?://\S+|t\.co/\S+", re.I)

JOB_PITCH = re.compile(r"(?i)\bjoin a rocketship\b|\bjoin the team\b")
EVENT_PITCH = re.compile(
    r"(?i)\b(?:meet your next|vip summits?|the lineup)\b"
)
EVENT_NAME = re.compile(r"(?i)\b(?:saastr|summit|annual)\b")
ANSWER_POINTER = re.compile(r"(?i)\bmy\b(?:\W+\w+){0,8}\W+answer to\b")
CLIP_POINTER = re.compile(r"(?i)\b(?:quick clip|podcast)\b")
STOP = {
    "a", "an", "the", "of", "and", "or", "to", "for", "in", "on", "at", "vs", "versus",
}


def words(text: str) -> list[str]:
    return [item.lower() for item in WORD.findall(text or "")]


def content_reasons(body: str) -> list[str]:
    text = body or ""
    tokens = words(text)
    reasons = []
    if JOB_PITCH.search(text):
        reasons.append("job_listing")
    if EVENT_PITCH.search(text) and EVENT_NAME.search(text):
        reasons.append("event_listing")
    if URL.search(text) and ANSWER_POINTER.search(text):
        reasons.append("link_pointer")
    if CLIP_POINTER.search(text) and (URL.search(text) or len(re.findall(r"@", text)) >= 2) and len(tokens) < 50:
        reasons.append("link_pointer")
    spans = QUOTE_SPAN.findall(text)
    quoted = sum(len(words(span)) for span in spans)
    outside = QUOTE_SPAN.sub(" ", text)
    if quoted and quoted / max(1, len(tokens)) >= 0.55 and len(words(outside)) <= 18:
        reasons.append("third_party_quotation")
    return reasons


def longest_shared_span(topic: str, body: str) -> int:
    left = [item for item in words(topic) if item not in STOP]
    right = words(body)
    if not left or not right:
        return 0
    best = 0
    for start in range(len(left)):
        for offset in range(len(right)):
            length = 0
            while (
                start + length < len(left)
                and offset + length < len(right)
                and left[start + length] == right[offset + length]
            ):
                length += 1
            if length > best:
                best = length
    return best


def _close(left: str, right: str) -> bool:
    return left == right or (len(left) >= 5 and len(right) >= 5 and (left.startswith(right) or right.startswith(left)))


def _overlap(topic: str, body: str) -> int:
    left = [item for item in words(topic) if item not in STOP]
    right = words(body)
    return sum(any(_close(item, other) for other in right) for item in left)


def topic_reasons(topic: str, body: str) -> list[str]:
    if not topic:
        return ["uncertain"]
    reasons = []
    # Five or more consecutive content words copied from the post is a punch line
    # or a concrete rule, not a short subject name.
    if longest_shared_span(topic, body) >= 5:
        reasons.append("excessive_copying")
    topic_words = words(topic)
    body_words = set(words(body))
    overlap = _overlap(topic, body)
    recommends = any(item.startswith("requir") or item in {"must", "should"} for item in topic_words)
    sequenced = "before" in topic_words and "before" in body_words
    if (recommends and overlap >= 4) or (sequenced and overlap >= 3):
        reasons.append("answer_leak")
    return reasons
