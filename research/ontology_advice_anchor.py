"""Conservative publication screen for advice claims in long source spans.

An imperative elsewhere in a multi-sentence quote must not turn a nearby
observation into a recommendation. This screen supplements, not replaces, the
recorded exact-span and semantic checks.
"""
from __future__ import annotations

import re

from research.ontology_validation import Proposal

VERSION = "ontology-advice-anchor.v1"

_STOP = {"a", "an", "and", "are", "as", "at", "be", "because", "by", "for", "from",
         "have", "in", "is", "it", "of", "on", "or", "that", "the", "their", "them",
         "there", "these", "this", "to", "with", "your", "you", "jason", "lemkin",
         "recommends", "discourages", "should"}
_IMPERATIVE = re.compile(
    r"^(?:\d+[.)]\s*|[#*\-]\s*)?(?:add|ask|be|build|create|demo|do|find|follow|"
    r"give|go|hire|let|look|make|pay|promote|put|respond|segment|set|talk|think|"
    r"treat|use)\b", re.I,
)
_RECOMMEND = re.compile(
    r"\b(?:should|must|need to|have to|you gotta|i (?:recommend|suggest)|"
    r"one (?:great|good|better) way is to|suggestion|word of advice)\b", re.I,
)
_DISCOURAGE = re.compile(
    r"\b(?:don['’]t|do not|shouldn['’]t|should not|never|avoid|discourage|"
    r"must not|not (?:a|the) (?:good|great) (?:idea|strategy))\b", re.I,
)
_PURPOSE = re.compile(r"\bto\s+(add|increase|improve|reduce|help|avoid|create|generate|drive|retain|boost|support)\b([^.,;]*)", re.I)


def _tokens(value: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", value.casefold())
    normalized = []
    for word in words:
        if word.endswith("ing") and len(word) > 5:
            word = word[:-3]
        elif word.endswith("s") and len(word) > 4:
            word = word[:-1]
        normalized.append(word)
    return {word for word in normalized if word not in _STOP and len(word) > 2}


def has_advice_anchor(claim: Proposal) -> bool:
    """Require an advice cue in the same clause as the claimed action.

    False negatives are intentionally safer than publishing an observation as
    author advice. The original candidate remains available for audit.
    """
    if claim.predicate not in {"recommends", "discourages"}:
        return True
    action = _tokens(claim.object)
    if not action:
        return False
    quote = re.sub(r"\s+", " ", claim.quote).strip()
    for clause in re.split(r"(?<=[.!?])\s+|\s*[;:]\s*", quote):
        clause = clause.strip(" \"“”'‘’")
        if not clause:
            continue
        if claim.predicate == "recommends":
            cue = bool(_RECOMMEND.search(clause) or _IMPERATIVE.match(clause))
        else:
            cue = bool(_DISCOURAGE.search(clause))
        if cue and action & _tokens(clause):
            return True
    return False


def publication_screen_reason(claim: Proposal) -> str | None:
    """Return a conservative withholding reason for a new machine claim."""
    if claim.predicate not in {"recommends", "discourages"}:
        return None
    if not has_advice_anchor(claim):
        return "advice_action_not_anchored_to_prescriptive_clause"
    purpose = _PURPOSE.search(claim.text)
    if purpose:
        purpose_words = _tokens(purpose.group(0))
        quote_words = _tokens(claim.quote)
        if not purpose_words.issubset(quote_words):
            return "purpose_not_verbatim_in_support_quote"
    return None


def screen_pass_candidates(results: list[dict]) -> dict[str, str]:
    """Explain every withheld directly bound candidate; retain the raw rows."""
    withheld = {}
    for result in results:
        if result.get("decision") != "automatic_pass_candidate" or not result.get("passage_chroma_ids"):
            continue
        claim = Proposal.model_validate(result["claim"])
        reason = publication_screen_reason(claim)
        if reason:
            withheld[result["claim_id"]] = reason
    return dict(sorted(withheld.items()))
