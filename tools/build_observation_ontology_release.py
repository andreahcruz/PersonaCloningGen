"""Publish v11 observations on a copied, verified v4 ontology release.

The prior JSON/DuckDB release is read only.  A new directory is created only
after extraction manifests and Chroma v2 identity have been checked.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import chromadb
import duckdb

from research.ontology_publication import expand_mapping, validate_automatic_evidence
from research.ontology_validation import VERIFY_PROMPT, digest
from research.ontology_validation_v11 import VERSION as V11_VERSION
from tools.verify_ontology_release import sha256

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def verified_release(directory: Path) -> dict:
    contract = read(directory / "release-contract.json")
    if contract.get("evidence_policy") != "human_reviewed_v1_plus_automatic_checked_v4":
        raise ValueError("Expected unchanged, verified v4 ontology release")
    for name, expected in contract["files"].items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Prior release artifact changed: {name}")
    if read(directory / "automatic-evidence.json").get("version") != "ontology-contract-auto.v4":
        raise ValueError("Prior automatic evidence policy changed")
    return contract


def read_run(directory: Path) -> tuple[list[dict], list[dict], dict]:
    manifest = read(directory / "manifest.json")
    summary = read(directory / "metrics" / "summary.json")
    catalog = directory / "config" / "sources.json"
    paths = sorted((directory / "raw" / "results").glob("*.json"))
    if (manifest.get("experiment_id") != directory.name
            or manifest.get("validator_version") != V11_VERSION
            or manifest.get("extraction_protocol") != "ontology-extraction.v11"
            or manifest.get("source_catalog_sha256") != sha256(catalog)
            or summary.get("candidates") != len(paths)):
        raise ValueError(f"Incomplete or changed v11 extraction: {directory}")
    hashes = manifest.get("code_sha256") or {}
    if not hashes or any(sha256(ROOT / name) != expected for name, expected in hashes.items()):
        raise ValueError(f"Extraction code changed since its recorded run: {directory}")
    return read(catalog), [read(path) for path in paths], manifest


def build(previous: Path, runs: list[Path], chroma_path: Path, out: Path) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite an ontology release")
    prior_contract = verified_release(previous)
    prior_evidence = read(previous / "automatic-evidence.json")
    sources_by_id, results_by_id, run_provenance = {}, {}, []
    for directory in runs:
        sources, results, manifest = read_run(directory)
        run_provenance.append({"run_id": directory.name,
                               "manifest_sha256": sha256(directory / "manifest.json"),
                               "summary_sha256": sha256(directory / "metrics" / "summary.json")})
        for source in sources:
            old = sources_by_id.setdefault(source["source_id"], source)
            if old != source:
                raise ValueError("Source identity changed between v11 runs")
        for result in results:
            old = results_by_id.setdefault(result["claim_id"], result)
            if old != result:
                raise ValueError("Claim identity changed between v11 runs")
    if not run_provenance:
        raise ValueError("No v11 extraction runs supplied")
    for old_source in [*(prior_evidence.get("legacy_evidence") or {}).get("sources", []),
                       *prior_evidence.get("sources", [])]:
        current = sources_by_id.get(old_source["source_id"])
        if current is not None and any(current.get(key) != old_source.get(key) for key in
                                       ("body_sha256", "group_id", "chroma_ids", "author_status")):
            raise ValueError("Previously admitted source identity changed in v11 extraction")
    collection = chromadb.PersistentClient(path=str(chroma_path)).get_collection("lemkin_train_only_v2_shadow")
    if collection.count() != 21193:
        raise ValueError("Chroma v2 document count changed")
    cache = {}
    for result in results_by_id.values():
        if result.get("decision") != "automatic_pass_candidate":
            continue
        source = sources_by_id[result["source_id"]]
        missing = [row_id for row_id in source["chroma_ids"] if row_id not in cache]
        for start in range(0, len(missing), 100):
            batch = collection.get(ids=missing[start:start + 100], include=["documents", "metadatas"])
            for row_id, document, metadata in zip(batch["ids"], batch["documents"], batch["metadatas"]):
                cache[row_id] = (document, metadata)
        if set(source["chroma_ids"]) - set(cache):
            raise ValueError("Missing Chroma v2 source row")
        passage_ids = []
        for row_id in source["chroma_ids"]:
            document, metadata = cache[row_id]
            if (metadata.get("split") != "train" or metadata.get("medium") != "blog"
                    or metadata.get("group_id") != source["group_id"]):
                raise ValueError("Chroma v2 row/source identity changed")
            if result["claim"]["quote"] in document:
                passage_ids.append(row_id)
        result["passage_chroma_ids"] = passage_ids
        result["passage_binding_status"] = "direct_passage" if passage_ids else "document_level_only"
    payload = {
        "version": "ontology-contract-auto.v5",
        "validation_scope": "automatic_contract_checks_not_human_approved",
        "validation_run_id": "+".join(item["run_id"] for item in run_provenance),
        "validator_version": V11_VERSION,
        "verifier_prompt_sha256": hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest(),
        "previous_evidence": prior_evidence,
        "sources": list(sources_by_id.values()),
        "results": list(results_by_id.values()),
        "provenance": {"previous_release_sha256": sha256(previous / "release-contract.json"),
                       "extraction_runs": run_provenance,
                       "chroma_v2_sqlite_sha256": sha256(chroma_path / "chroma.sqlite3")},
        "limitations": ["Automatically checked does not mean human-approved or guaranteed true.",
                        "Dataset-attributed source authorship has no independent byline proof.",
                        "Extraction is bounded; the 21,193-passage index is unchanged."],
    }
    validated = validate_automatic_evidence(payload)
    prior_mapping = read(previous / "chroma-v2-mapping.json")
    mapping = expand_mapping(prior_mapping, payload)
    canonical = {row["assertion_id"]: row for row in
                 expand_mapping({"assertions": [], "admitted_chroma_ids": []}, payload)["assertions"]}
    for index, row in enumerate(mapping["assertions"]):
        if row.get("validation_origin") == "automated":
            matching = canonical.get(row["assertion_id"])
            if matching is None:
                raise ValueError("Automatic row missing from canonical evidence")
            mapping["assertions"][index] = matching
    if mapping["chroma"].get("collection") != "lemkin_train_only_v2_shadow":
        raise ValueError("Release mapping is not bound to Chroma v2")
    bindings = dict(prior_mapping.get("row_bindings") or {})
    for source in sources_by_id.values():
        for row_id in source["chroma_ids"]:
            expected = {"group_id": source["group_id"], "split": "train"}
            if row_id in bindings and bindings[row_id] != expected:
                raise ValueError("Chroma row is bound to conflicting source versions")
            bindings[row_id] = expected
    if set(mapping["admitted_chroma_ids"]) - set(bindings):
        raise ValueError("Released mapping has an unbound Chroma row")
    mapping["row_bindings"] = {row_id: bindings[row_id] for row_id in sorted(mapping["admitted_chroma_ids"])}

    out.mkdir(parents=True)
    for name in ("published-snapshot.json", "package-files.sha256", "published-evidence.duckdb"):
        shutil.copyfile(previous / name, out / name)
    write_new(out / "automatic-evidence.json", payload)
    write_new(out / "chroma-v2-mapping.json", mapping)
    connection = duckdb.connect(str(out / "published-evidence.duckdb"))
    try:
        connection.execute("BEGIN TRANSACTION")
        connection.execute("UPDATE automatic_evidence_archive SET payload_json=? WHERE id=1",
                           [json.dumps(payload, ensure_ascii=False)])
        for table in ("automatic_supports", "automatic_conflicts", "automatic_assertions", "automatic_sources"):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
        connection.execute("CREATE TABLE automatic_sources (source_id VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL)")
        connection.execute("CREATE TABLE automatic_assertions (assertion_id VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL)")
        connection.execute("CREATE TABLE automatic_supports (assertion_id VARCHAR PRIMARY KEY, source_id VARCHAR NOT NULL, start_offset INTEGER NOT NULL, end_offset INTEGER NOT NULL, quote VARCHAR NOT NULL)")
        connection.execute("CREATE TABLE automatic_conflicts (assertion_id VARCHAR PRIMARY KEY)")
        all_sources = {row["source_id"]: row for row in [
            *(prior_evidence.get("legacy_evidence") or {}).get("sources", []),
            *prior_evidence.get("sources", []), *sources_by_id.values()]}
        for source in all_sources.values():
            connection.execute("INSERT INTO automatic_sources VALUES (?, ?)",
                               [source["source_id"], json.dumps(source, ensure_ascii=False)])
        for row in canonical.values():
            connection.execute("INSERT INTO automatic_assertions VALUES (?, ?)",
                               [row["assertion_id"], json.dumps(row, ensure_ascii=False)])
            connection.execute("INSERT INTO automatic_supports VALUES (?, ?, ?, ?, ?)",
                               [row["assertion_id"], row["document_id"], row["start"], row["end"], row["support_quote"]])
        for identifier in mapping["automatic_conflicts"]:
            connection.execute("INSERT INTO automatic_conflicts VALUES (?)", [identifier])
        for key, value in (("automatic_evidence_sha256", digest(payload)),
                           ("automatic_mapping_sha256", digest(mapping))):
            connection.execute("UPDATE metadata SET value=? WHERE key=?", [value, key])
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    connection = duckdb.connect(str(out / "published-evidence.duckdb"), read_only=True)
    try:
        archived = json.loads(connection.execute("SELECT payload_json FROM automatic_evidence_archive WHERE id=1").fetchone()[0])
        stored = {row[0]: json.loads(row[1]) for row in connection.execute("SELECT * FROM automatic_assertions").fetchall()}
        if archived != payload or stored != canonical:
            raise ValueError("JSON/DuckDB automatic evidence parity failed")
    finally:
        connection.close()
    files = {name: sha256(out / name) for name in (
        "published-evidence.duckdb", "published-snapshot.json", "package-files.sha256",
        "automatic-evidence.json", "chroma-v2-mapping.json")}
    release = {**prior_contract,
               "release_id": "ontology-auto-" + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16],
               "files": files, "evidence_policy": "human_reviewed_v1_plus_automatic_checked_v5",
               "human_approved_claims": 1,
               "automatically_checked_claims": len(canonical),
               "raw_v11_pass_candidates": sum(row.get("decision") == "automatic_pass_candidate"
                                              for row in results_by_id.values()),
               "validated_after_passage_binding": len(validated),
               "release_timestamp": datetime.now(timezone.utc).isoformat(),
               "limitations": payload["limitations"]}
    write_new(out / "release-contract.json", release)
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--chroma", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.previous, args.runs, args.chroma, args.out), indent=2))
