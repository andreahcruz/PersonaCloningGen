from __future__ import annotations

import json

from tools.merge_ontology_screening import _unsafe_advice_shape, merge, write_new
from research.ontology_validation import VERSION


def test_same_quote_does_not_inflate_automatic_claim_count(tmp_path):
    prior = tmp_path / "prior"
    addition = tmp_path / "addition"
    out = tmp_path / "merged"
    source = [{"source_id": "s1", "body": "Do this.", "body_sha256": "placeholder"}]
    write_new(prior / "sources.json", source)
    write_new(addition / "config/sources.json", source)
    write_new(prior / "manifest.json", {"validator_version": VERSION})
    write_new(addition / "manifest.json", {"evaluation": {"judge_config": {"validator_version": VERSION}}})
    base = {"source_id": "s1", "programmatic": {"quote_sha256": "q"},
            "decision": "automatic_pass_candidate", "claim": {"subject": "Jason Lemkin",
            "object": "doing this", "conditions": [], "time": None, "predicate": "recommends", "quantities": []}}
    write_new(prior / "results/a.json", {**base, "claim_id": "a"})
    write_new(prior / "summary.json", {"claims": 1})
    write_new(addition / "raw/results/b.json", {**base, "claim_id": "b"})
    write_new(addition / "metrics/summary.json", {"candidates": 1})

    summary = merge(prior, addition, out)

    assert summary["current_candidates"] == 1
    assert summary["novel_candidates"] == 0
    assert summary["quarantine_reasons"]["b"] == "same_source_evidence_duplicate"
    assert json.loads((out / "results/b.json").read_text())["decision"] == "review_required"


def test_observation_stuffed_into_discourages_is_withheld():
    assert _unsafe_advice_shape({"claim": {"predicate": "discourages",
           "object": "you don't have the team, so you aren't ready"}})
    assert not _unsafe_advice_shape({"claim": {"predicate": "discourages",
           "object": "raising prices as a growth strategy"}})
