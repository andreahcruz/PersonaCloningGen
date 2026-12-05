"""Failure codes for automated topic repair.

Repairable codes may be sent back to the generator at most twice.
Nonrepairable codes reject the topic pair and do not ask for a rewrite.
"""

REPAIRABLE = {
    "negation_reversal",
    "comparison_reversal",
    "causal_reversal",
    "stance_stronger_than_post",
    "unsupported_fact",
    "wrong_measure",
    "answer_leak",
    "excessive_copying",
    "too_vague",
    "not_a_user_topic",
    "uncertain",
}

NONREPAIRABLE = {
    "advertisement",
    "event_listing",
    "job_listing",
    "link_pointer",
    "third_party_quotation",
    "insufficient_context",
    "content_type_mismatch",
    "repost_or_quote",
}

CONTENT_CLASS_REASONS = {
    "job_ad": "job_listing",
    "event_schedule": "event_listing",
    "promotion": "advertisement",
    "link_pointer": "link_pointer",
    "repost_or_quote": "repost_or_quote",
    "ambiguous": "content_type_mismatch",
}


def route(reasons: list[str]) -> str:
    """Return repair, reject, or accept for a combined reason list."""
    found = set(reasons)
    if found & NONREPAIRABLE:
        return "reject"
    if found & REPAIRABLE:
        return "repair"
    return "accept"
