"""Metadata-only style and topic classes for admitted social posts.

Word count is not a quality score. A short observation can be eligible.
An announcement can be correctly recognized and still be ineligible.
"""
from __future__ import annotations

import re

VERSION = "content-class-v1"

URL_RE = re.compile(r"https?://\S+|t\.co/\S+", re.I)
CLOCK_RE = re.compile(r"\b\d{1,2}:\d{2}\s*(?:[AaPp]\.?[Mm]\.?)?\b")
JOB_RE = re.compile(
    r"(?i)\b(?:we(?:'|’)re hiring|now hiring|job opening|open role|apply now|"
    r"join our team|we(?:'|’)re looking for)\b"
)
JOIN_COMPANY_RE = re.compile(r"\b[Jj]oin\s+[A-Z][A-Za-z0-9.&]+\b")
NEAR_HIRING_RE = re.compile(r"(?i)\b(?:employees|hiring)\b")
EVENT_GUIDE_RE = re.compile(
    r"(?i)\b(?:your guide to day|day one at|day two of|speaker lineup|"
    r"top\s+\d+\s+reasons to come|reasons to come to)\b"
)
EVENT_CTA_RE = re.compile(
    r"(?i)\b(?:want to speak|want to sponsor|final call to submit|speaker application|"
    r"see you there|see you at|see everyone at|come hear|come see us|save the date|"
    r"grab your tickets?|get your tickets?)\b"
)
SPEAKER_RE = re.compile(r"\b(?:CEO|CTO|CRO|CMO|CCO|CFO|COO)\b")
EVENT_WORD_RE = re.compile(
    r"(?i)\b(?:saastr|annual|summit|bootcamp|agenda|session|hanger|speakers?)\b"
)
PROMO_RE = re.compile(
    r"(?i)\b(?:sign up|register now|link in (?:the )?comments|now solves this|"
    r"book a demo|webinar)\b"
)
POINTER_RE = re.compile(r"(?i)\b(?:my answer to|answer by|via\s+@)\b")
RT_RE = re.compile(r"(?i)^\s*RT\s+@")
HELD_AUTHORSHIP = {"confirmed_third_party", "collaborative_or_mixed", "uncertain"}
POSITIVE = {"original_argument", "short_observation", "authentic_question", "personal_anecdote"}


def content_words(body: str) -> list[str]:
    return [word for word in URL_RE.sub(" ", body or "").split() if word]


def classify(body: str, meta: dict | None = None) -> dict:
    """Return one content class plus independent eligibility flags."""
    meta = meta or {}
    text = body or ""
    leftover = content_words(text)
    urls = URL_RE.findall(text)
    clocks = CLOCK_RE.findall(text)
    authorship = meta.get("authorship") or ""
    reasons: list[str] = []

    def finish(content_class: str, why: str) -> dict:
        reasons.append(why)
        eligible = content_class in POSITIVE
        return {
            "classifier_version": VERSION,
            "content_class": content_class,
            "style_eligible": eligible,
            "topic_eligible": eligible,
            "reject_reason": None if eligible else why,
            "class_reasons": reasons,
        }

    if authorship in HELD_AUTHORSHIP:
        return finish("ambiguous", "authorship_not_established")
    if meta.get("is_repost_or_quote") or RT_RE.search(text):
        return finish("repost_or_quote", "repost_or_quoted_repost")
    join_company = JOIN_COMPANY_RE.search(text)
    near_hiring = bool(join_company and NEAR_HIRING_RE.search(text))
    if near_hiring and join_company is not None:
        start = max(0, join_company.start() - 180)
        end = min(len(text), join_company.end() + 180)
        near_hiring = bool(NEAR_HIRING_RE.search(text[start:end]))
    if JOB_RE.search(text) or near_hiring:
        return finish("job_ad", "job_advertisement")
    speaker_list = len(SPEAKER_RE.findall(text)) >= 5 and len(text.split()) < 160
    event_listing = bool(EVENT_GUIDE_RE.search(text)) or speaker_list
    timed_event = len(clocks) >= 2 and bool(EVENT_WORD_RE.search(text))
    if event_listing or timed_event:
        return finish("event_schedule", "event_schedule_or_listing")
    if EVENT_CTA_RE.search(text) and (EVENT_WORD_RE.search(text) or re.search(r"\b20\d{2}\b", text)):
        return finish("promotion", "event_or_attendance_promotion")
    if urls and PROMO_RE.search(text):
        return finish("promotion", "signup_or_webinar_promotion")
    if urls and (len(leftover) < 12 or POINTER_RE.search(text)):
        return finish("link_pointer", "link_dependent_pointer")
    bare = text.strip()
    if bare[:1] in {'"', "“"} and len(leftover) <= 40 and bare.count('"') + bare.count("“") + bare.count("”") >= 2:
        outside = re.sub(r'["“][^"”]*["”]', " ", bare)
        if len(outside.split()) <= 3:
            return finish("ambiguous", "third_party_quotation")
    if len(leftover) < 6:
        return finish("ambiguous", "insufficient_context")
    if text.strip().endswith("?") and not urls and len(text.split()) < 80:
        return finish("authentic_question", "original_question")
    if re.search(r"\bI\b", text) and re.search(
        r"(?i)\b(?:yesterday|the other day|last week|last month|this morning|I almost|I just|started to)\b",
        text,
    ):
        return finish("personal_anecdote", "first_person_experience")
    if len(text.split()) < 45:
        return finish("short_observation", "short_original_observation")
    return finish("original_argument", "substantive_original_post")
