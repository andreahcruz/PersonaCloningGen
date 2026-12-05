"""October 2026 evaluation entry point.

Scoring functions are imported from host_finetune.persona_evaluator.
This module does not redefine style, perspective, writing, or claim formulas.
"""

from __future__ import annotations

import sys

from shared.repo import repo_root


def october_evaluator():
    """Return the active evaluator module after checking its profile name."""
    root = str(repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    from host_finetune import persona_evaluator

    policy = persona_evaluator.policy()
    profile = policy.get("active_profile")
    if profile != "october-2026.v1":
        raise RuntimeError(
            f"Active profile is {profile!r}. This handoff requires october-2026.v1."
        )
    return persona_evaluator


def policy_summary() -> dict:
    evaluator = october_evaluator()
    policy = evaluator.policy()
    return {
        "active_profile": policy["active_profile"],
        "baseline_commit": policy["baseline_commit"],
        "core_schema": policy["core_schema"],
        "entrypoint": "host_finetune.persona_evaluator",
        "functions": [
            "style_distance",
            "style_features",
            "perspective_features",
            "evaluate_row",
            "summarize_model",
            "rank_models",
        ],
        "excluded_selectors": policy.get("excluded_selectors"),
    }
