from backend.ontology import OntologyRetriever


class Collection:
    def __init__(self, hits):
        self.hits = hits
        self.requested = None

    def query(self, *, query_embeddings, n_results, where, include):
        self.requested = n_results
        return {"ids": [[row["id"] for row in self.hits[:n_results]]],
                "documents": [[row["text"] for row in self.hits[:n_results]]],
                "metadatas": [[{"split": "train"} for _ in self.hits[:n_results]]],
                "distances": [[0.1 for _ in self.hits[:n_results]]]}


def _retriever(monkeypatch, hits, assertions):
    collection = Collection(hits)
    retriever = OntologyRetriever({"ONTOLOGY_RAG_ENABLED": "true"})
    mapping = {"assertions": assertions,
               "admitted_chroma_ids": [row["id"] for row in hits],
               "snapshot_sha256": "snapshot", "bundle_sha256": "bundle"}
    monkeypatch.setattr(retriever, "_load_bundle", lambda: ({}, {"eligible": set()}, {}))
    monkeypatch.setattr(retriever, "_load_mapping", lambda *_: mapping)
    monkeypatch.setattr(retriever, "_verify_embedding_model", lambda: {})
    monkeypatch.setattr(retriever, "_verify_release", lambda: {
        "max_cosine_distance": 0.3, "release_id": "test-release",
        "files": {"package-files.sha256": "package"}})
    monkeypatch.setattr(retriever, "_collection", lambda: collection)
    monkeypatch.setattr(retriever, "_verify_collection", lambda *_: 21193)
    monkeypatch.setattr(retriever, "_verify_mapped_rows", lambda *_: None)
    return retriever, collection


def _claim(index):
    return {"assertion_id": f"claim-{index}", "claim": f"Claim {index}",
            "support_quote": f"Supported quote {index}", "support_type": "passage",
            "document_id": f"source-{index}", "source_url": f"https://example.test/{index}",
            "chroma_ids": [f"train_{index}"]}


def test_retrieval_checks_more_than_four_candidate_passages_before_support_gate(monkeypatch):
    hits = [{"id": f"train_{i}", "text": f"Unrelated passage {i}"} for i in range(1, 5)]
    hits.append({"id": "train_5", "text": "Supported quote 5 is here."})
    retriever, collection = _retriever(monkeypatch, hits, [_claim(5)])
    result = retriever.retrieve([0.0] * 768)
    assert collection.requested == 5
    assert result["status"] == "complete"
    assert [row["assertion_id"] for row in result["claims"]] == ["claim-5"]


def test_retrieval_still_caps_final_sources_at_four(monkeypatch):
    hits = [{"id": f"train_{i}", "text": f"Supported quote {i} is here."} for i in range(1, 6)]
    retriever, _ = _retriever(monkeypatch, hits, [_claim(i) for i in range(1, 6)])
    result = retriever.retrieve([0.0] * 768)
    assert len(result["claims"]) == 4
    assert any(row["reason"] == "source_cap" for row in result["exclusions"])
