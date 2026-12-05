import hashlib
import json

from tools.ontology_extraction_v10 import Extraction, run


class EmptyModel:
    calls = 0

    def verify_identity(self):
        pass

    def request(self, kind, _prompt, _payload, schema):
        assert kind == "extract" and schema is Extraction
        self.calls += 1
        return Extraction(claims=[]), {"request_id": "synthetic"}


def test_v10_records_an_empty_run_without_making_claims_eligible(tmp_path):
    body = "Add value in the first interaction."
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps([{"source_id": "s1", "title": "Article", "body": body,
        "body_sha256": hashlib.sha256(body.encode()).hexdigest(), "split": "train",
        "chroma_ids": ["train_1"], "author_status": "dataset_attributed_unverified"}]))
    summary = run(catalog, tmp_path / "run", model=EmptyModel())
    assert summary["candidates"] == summary["runtime_eligible"] == 0
    assert summary["model_calls"] == 1
    assert json.loads((tmp_path / "run" / "raw" / "invalid-candidates.json").read_text()) == []
