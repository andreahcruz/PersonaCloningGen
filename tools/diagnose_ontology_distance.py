"""Read-only development diagnostic for the ontology passage-distance gate.

This does not change the frozen release, tune on gold, or call the writer.
Every newly covered question still needs evidence-relevance inspection before
any threshold change can be proposed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import chromadb

from backend.main import ollama_embed


def run(release: Path, questions: Path, chroma: Path, out: Path) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite distance diagnostic")
    rows = json.loads(questions.read_text(encoding="utf-8"))["questions"]
    if len(rows) != 24 or len({row["id"] for row in rows}) != 24:
        raise ValueError("Only the frozen 24 development questions may tune retrieval")
    mapping = json.loads((release / "chroma-v2-mapping.json").read_text(encoding="utf-8"))
    contract = json.loads((release / "release-contract.json").read_text(encoding="utf-8"))
    if (mapping["chroma"]["collection"] != "lemkin_train_only_v2_shadow"
            or contract["chroma"]["documents"] != 21193):
        raise ValueError("Unexpected Chroma v2 identity")
    collection = chromadb.PersistentClient(path=str(chroma)).get_collection("lemkin_train_only_v2_shadow")
    if collection.count() != 21193:
        raise ValueError("Chroma v2 row count changed")
    admitted = [int(value.removeprefix("train_")) for value in mapping["admitted_chroma_ids"]]
    thresholds = (0.30, 0.36, 0.40, 0.45)
    outcomes = []
    for question in rows:
        embedding = ollama_embed(question["topic"], "http://127.0.0.1:11434", "nomic-embed-text")
        raw = collection.query(query_embeddings=[embedding], n_results=min(50, len(admitted)),
                               where={"row_id": {"$in": admitted}},
                               include=["documents", "distances"])
        hits = {row_id: (rank + 1, float(raw["distances"][0][rank]), raw["documents"][0][rank])
                for rank, row_id in enumerate(raw["ids"][0])}
        candidates = []
        for claim in mapping["assertions"]:
            supported = [(row_id, *hits[row_id][:2]) for row_id in claim["chroma_ids"]
                         if row_id in hits and claim["support_quote"] in hits[row_id][2]]
            if supported:
                best = min(supported, key=lambda item: (item[2], item[0]))
                candidates.append({"assertion_id": claim["assertion_id"], "claim": claim["claim"],
                                   "row_id": best[0], "rank": best[1], "distance": best[2]})
        candidates.sort(key=lambda item: (item["distance"], item["assertion_id"]))
        outcomes.append({"id": question["id"], "topic": question["topic"],
                         "covered_at": {str(value): any(item["distance"] <= value for item in candidates)
                                        for value in thresholds},
                         "nearest_passage_supported_claims": candidates[:5]})
    result = {"version": "ontology-distance-diagnostic.v1", "scope": "24 development questions only",
              "release_id": contract["release_id"], "current_threshold": contract["max_cosine_distance"],
              "coverage_by_threshold": {str(value): sum(row["covered_at"][str(value)] for row in outcomes)
                                        for value in thresholds},
              "warning": "Distance coverage is not relevance or answer correctness; gold was not used.",
              "rows": outcomes}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--chroma", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.release, args.questions, args.chroma, args.out)
    print(json.dumps(report["coverage_by_threshold"], indent=2))
