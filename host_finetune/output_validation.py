"""Heuristic checks for a production draft.

The draft is not rewritten. These checks reuse the existing length, completion,
repetition, and quantity helpers. They are not a verified factual assessment
and they do not call a model.
"""
from __future__ import annotations

from host_finetune.completion_assessment import assess
from host_finetune.instruction_judge import (
    DOMINANT_TOKEN_CAP,
    REPEATED_4GRAM_CAP,
    dominant_token_fraction,
    repeated_4gram_fraction,
)
from host_finetune.medium_guidance import PLATFORM_CHAR_LIMITS, validate_output
from host_finetune.numeric_grounding import evaluate_numeric_grounding, extract_quantities

EVALUATOR = "production-output-validation.v1"
HEURISTIC_NOTE = (
    "Word count, platform length, endings, repetition, missing supplied quantities, "
    "and unsupported quantities are heuristic warnings. They are not a verified factual assessment."
)


def validate_draft(
    medium: str,
    text: str,
    request: str,
    *,
    hit_ceiling: bool = False,
    stop_reason: str = "unspecified",
) -> dict:
    """Return warnings for ``text``. ``text`` is not truncated or replaced."""
    original = text or ""
    length = validate_output(medium, original, hit_ceiling=hit_ceiling)
    completion = assess(medium, original, stop_reason=stop_reason, hit_ceiling=hit_ceiling)
    numeric = evaluate_numeric_grounding(original, request or "", [], enabled=True)
    supplied = extract_quantities(request or "")
    present = {item["canonical"] for item in extract_quantities(original)}
    missing = [item for item in supplied if item["canonical"] not in present]
    repeated = repeated_4gram_fraction(original)
    dominant = dominant_token_fraction(original)
    repetition = repeated >= REPEATED_4GRAM_CAP or dominant >= DOMINANT_TOKEN_CAP
    incomplete = not completion["finished"]
    return {
        "evaluator": EVALUATOR,
        "heuristic": True,
        "verified_factual_assessment": False,
        "draft_rewritten": False,
        "words": length["words"],
        "characters": length["characters"],
        "platform_limit": PLATFORM_CHAR_LIMITS.get(length["medium"]),
        "platform_compliant": not length["over_platform_limit"],
        "over_platform_limit": length["over_platform_limit"],
        "incomplete_ending": incomplete,
        "completion_reason": completion["reason"],
        "closing_class": completion["closing_class"],
        "hit_ceiling": bool(hit_ceiling),
        "repetition_warning": repetition,
        "repetition": {
            "repeated_4gram_fraction": round(repeated, 4),
            "dominant_token_fraction": round(dominant, 4),
            "repeated_4gram_cap": REPEATED_4GRAM_CAP,
            "dominant_token_cap": DOMINANT_TOKEN_CAP,
            "source": "instruction-judge.v3 caps used only as warnings",
        },
        "potential_missing_supplied_quantities": [_quantity(item) for item in missing],
        "potential_unsupported_quantities": [_quantity(item) for item in numeric["unsupported"]],
        "quantity_check": "heuristic comparison with the user request. Retrieved passages are not treated as evidence.",
        "notes": [HEURISTIC_NOTE],
    }


def _quantity(item: dict) -> dict:
    return {"value": item.get("value"), "canonical": item.get("canonical")}
