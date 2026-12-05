"""Versioned direct-advice correction; published v8 behavior remains unchanged."""
from __future__ import annotations

import re

from research.ontology_validation import Proposal, programmatic_checks, verify_claim

VERSION = "ontology-automation.v9"

_DIRECT_IMPERATIVE = re.compile(
    r"(?:^|[.!?]\s+)(?:Add|Be|Find|Talk|Look|Give|Build|Respond|Follow|Ask|"
    r"Make|Use|Let|Do|Don['’]t|Hire|Promote|Pay|Create|Put|Set|Go|Think)\b",
    re.I,
)
_EXPLICIT_METHOD = re.compile(r"^\s*(?:one\s+)?(?:great|good|better)\s+way\s+is\s+to\b", re.I)


def programmatic_checks_v9(source: dict, claim: Proposal) -> dict:
    result = programmatic_checks(source, claim)
    if (claim.predicate == "recommends"
            and "observation_not_explicit_author_advice" in result["issues"]
            and (_DIRECT_IMPERATIVE.search(claim.quote) or _EXPLICIT_METHOD.search(claim.quote))
            and claim.speaker == "Jason Lemkin"
            and source.get("author_status") in {"human_admitted", "dataset_attributed_unverified"}
            and not re.search(r"\b(?:they|he|she|we|i)\s+(?:add|be|find|talk|look|give|build|"
                              r"respond|follow|ask|make|use|let|hire|promote|pay|create|put|set|go|think)\b",
                              claim.quote, re.I)):
        result["issues"] = [issue for issue in result["issues"]
                            if issue != "observation_not_explicit_author_advice"]
        result["passed"] = not result["issues"]
    return result


def verify_claim_v9(source: dict, claim: Proposal, model) -> dict:
    return verify_claim(source, claim, model, checks_fn=programmatic_checks_v9,
                        validator_version=VERSION)
