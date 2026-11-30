import json

from tools.audit_targeted_ontology_candidates import audit


def test_same_evidence_is_not_counted_as_novel(tmp_path):
    release = tmp_path / "release.json"
    release.write_text(json.dumps({"results": [{
        "claim_id": "old", "source_id": "source-a", "decision": "automatic_pass_candidate",
        "programmatic": {"quote_sha256": "quote-hash"},
    }]}))
    run = tmp_path / "run"
    (run / "results").mkdir(parents=True)
    (run / "results" / "new.json").write_text(json.dumps({
        "claim_id": "new", "source_id": "source-a", "decision": "automatic_pass_candidate",
        "programmatic": {"quote_sha256": "quote-hash"},
        "claim": {"text": "Same evidence, revised phrasing"},
    }))
    result = audit(release, [run])
    assert result["automatic_pass_candidate_count"] == 1
    assert result["same_evidence_duplicate_count"] == 1
    assert result["novel_pass_candidates"] == []
    assert result["published_from_runs"] == 0
