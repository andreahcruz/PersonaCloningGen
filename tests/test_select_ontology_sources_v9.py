import hashlib

from tools.select_ontology_sources_v9 import title_group, validate_article, select_sources


def _record():
    return {"title": "How to Win with SaaS", "content": "A precise passage about customers.",
            "url": "https://example.com/article", "date": "2025-01-01"}


def _get_for(record):
    return lambda **kwargs: {"ids": kwargs["ids"],
                              "documents": [record["content"] for _ in kwargs["ids"]],
                              "metadatas": [{"split": "train", "medium": "blog",
                                             "group_id": title_group(record["title"])} for _ in kwargs["ids"]]}


def test_source_admission_requires_exact_passage_and_excludes_gold_family():
    record = _record()
    source, status = validate_article(record, ["train_1"], _get_for(record), gold_groups=set())
    assert status == "admitted_for_candidate_extraction_only"
    assert source["author_status"] == "dataset_attributed_unverified"
    assert source["body_sha256"] == hashlib.sha256(record["content"].encode()).hexdigest()
    assert validate_article(record, ["train_1"], _get_for(record),
                            gold_groups={title_group(record["title"])})[1] == "gold_family"
    bad_get = lambda **_: {"ids": ["train_1"], "documents": ["unrelated text"],
                           "metadatas": [{"split": "train", "medium": "blog",
                                          "group_id": title_group(record["title"])}]}
    assert "mismatch" in validate_article(record, ["train_1"], bad_get, gold_groups=set())[1]


def test_ambiguous_cleaned_title_is_not_admitted():
    record = _record()
    group = title_group(record["title"])
    questions = [{"id": str(i), "question": "customers?"} for i in range(24)]
    admitted = [{"author_status": "human_admitted", "group_id": f"old-{i}",
                 "url": f"https://example.com/old-{i}"} for i in range(24)]

    class Collection:
        def query(self, **kwargs):
            return {"ids": [["train_1"]], "metadatas": [[{"group_id": group}]],
                    "distances": [[0.1]]}

    selected, trace = select_sources(questions, admitted, [record, record],
                                     {group: ["train_1"]}, Collection(),
                                     lambda _: [0.0] * 768, gold_groups=set())
    assert not selected
    assert any(row["status"] == "ambiguous_or_missing_cleaned_title" for row in trace["admission_audit"])
