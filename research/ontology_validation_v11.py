"""Versioned factual-observation claim contract; historical v8/v9 stays frozen.

``observes`` records what the article says, not advice from its author.  It is
deliberately narrower than a generic graph edge: an exact, uniquely located
source span and the same semantic checks as the four original predicates are
still required before publication.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import ConfigDict, Field

from research.ontology_validation import Proposal, programmatic_checks, verify_claim
from research.ontology_validation_v9 import programmatic_checks_v9


VERSION = "ontology-automation.v11"
PREDICATES = ("has_metric", "has_role", "recommends", "discourages", "observes")


class ProposalV11(Proposal):
    model_config = ConfigDict(extra="forbid", strict=True)
    predicate: Literal["has_metric", "has_role", "recommends", "discourages", "observes"]
    text: str = Field(min_length=12, max_length=1200)


def programmatic_checks_v11(source: dict, claim: ProposalV11) -> dict:
    if claim.predicate != "observes":
        return programmatic_checks_v9(source, claim)
    # The v8 checks retain unique exact quotes, source hashes, number bindings,
    # and verbatim condition/time fields.  Advice-specific gates do not apply.
    result = programmatic_checks(source, claim)
    issues = set(result["issues"])
    if claim.speaker != "Jason Lemkin":
        issues.add("observation_speaker_is_not_admitted_author")
    if not claim.subject.strip() or claim.subject.casefold() not in claim.text.casefold():
        issues.add("observation_subject_not_named")
    if (re.search(r"\b(?:recommends?|discourages?|should|must|ought to)\b", claim.text, re.I)
            or re.match(r"\s*(?:do|don't|avoid|hire|build|use)\b", claim.text, re.I)):
        issues.add("advice_mislabeled_as_observation")
    if claim.object.strip().casefold() in {"observation", "fact", "statement", "result"}:
        issues.add("observation_object_too_vague")
    # A source quotation must assert something.  Headings, questions and
    # hypothetical examples alone cannot become factual observations.
    if claim.quote.strip().endswith("?"):
        issues.add("question_not_observation")
    if re.search(r"\b(?:imagine|suppose|for example,? if)\b", claim.quote, re.I):
        issues.add("hypothetical_not_observation")
    result["issues"] = sorted(issues)
    result["passed"] = not issues
    return result


def verify_claim_v11(source: dict, claim: ProposalV11, model) -> dict:
    return verify_claim(source, claim, model, checks_fn=programmatic_checks_v11,
                        validator_version=VERSION)
