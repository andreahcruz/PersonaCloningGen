"""Write the frozen independent-panel manifest from the eligibility audit."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
audit = json.loads((Path(__file__).resolve().parents[1] / "metrics/eligibility_audit.json").read_text(encoding="utf-8"))
manifest = {
    "frozen_before_generation": "2026-11-29",
    "source": "public SaaStr pages fetched into D:/hf-models/quarantine/lemkin-independent after the 2026-03-26 local scrape",
    "fetched": audit["fetched"],
    "lemkin_byline": audit["lemkin_byline"],
    "eligible_families": audit["eligible_families"],
    "panel_size": audit["panel_size"],
    "reserved_for_integrated_evaluation": audit["reserved_size"],
    "reserved_not_generated": True,
    "shuffle_seed": 29848,
    "generation_contract": {
        "instruction": "Write a blog post in the style of Jason Lemkin about: {title}",
        "temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.15,
        "max_new_tokens": 2008,
        "persona": False,
        "format_profile": False,
        "dense_retrieval": False,
        "lightrag": False,
        "steering": False,
        "revision": False,
    },
    "decision_rule": {
        "style_mean_difference_at_or_below": -0.025,
        "style_interval_entirely_below_zero": True,
        "perspective_mean_difference_not_above": 0.05,
        "perspective_interval_not_entirely_above_zero": True,
        "family_bootstrap_seed": 298,
        "seeds_averaged_within_family": True,
        "incomplete_ending_diagnostic": "descriptive_not_a_gate",
    },
    "finalists": ["checkpoint_250", "original_dpo", "blog_pass1", "multitask_pass2"],
    "panel": audit["panel"],
    "reserved_urls": audit["reserved_urls"],
}
destination = ROOT / "research_campaign/INDEPENDENT_EVALUATION_MANIFEST.json"
destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(destination, "panel", len(manifest["panel"]), "reserved", len(manifest["reserved_urls"]))
