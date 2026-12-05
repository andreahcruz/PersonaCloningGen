"""Publish a new v9 ontology release, preserving the old human and v8 evidence.

Input extraction runs are immutable experiment directories. A claim count is
never a release gate; exact support, contract parity, and safe mapping are.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import duckdb
import chromadb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.ontology_publication import expand_mapping, validate_automatic_evidence
from research.ontology_advice_anchor import VERSION as ADVICE_SCREEN_VERSION, screen_pass_candidates
from research.ontology_validation import VERIFY_PROMPT, digest
from research.ontology_validation_v9 import VERSION as V9_VERSION
from tools.verify_ontology_release import sha256


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_new(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _verified_files(directory: Path) -> dict:
    contract = _read(directory / "release-contract.json")
    for name, expected in contract["files"].items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Input release artifact changed: {name}")
    return contract


def _read_run(directory: Path) -> tuple[list[dict], list[dict], dict]:
    manifest = _read(directory / "manifest.json")
    summary = _read(directory / "metrics" / "summary.json")
    catalog = directory / "config" / "sources.json"
    result_paths = sorted((directory / "raw" / "results").glob("*.json"))
    if (manifest.get("experiment_id") != directory.name
            or manifest.get("validator_version") != V9_VERSION
            or manifest.get("source_catalog_sha256") != sha256(catalog)
            or summary.get("candidates") != len(result_paths)):
        raise ValueError(f"Extraction experiment incomplete, failed, or changed: {directory}")
    code_hashes = manifest.get("code_sha256") or {}
    if not code_hashes or any(sha256(ROOT / name) != value for name, value in code_hashes.items()):
        raise ValueError(f"Extraction code changed since recorded experiment: {directory}")
    return _read(catalog), [_read(path) for path in result_paths], manifest, summary


def build(human_source: Path, previous_auto: Path, runs: list[Path], chroma_path: Path, out: Path) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite an ontology release")
    human_contract = _verified_files(human_source)
    old_contract = _verified_files(previous_auto)
    if old_contract.get("evidence_policy") != "human_reviewed_v1_plus_automatic_checked_v2":
        raise ValueError("Expected the prior v8 automatic release")
    # A portable handoff may contain only the fully verified v8 release. Its
    # published snapshot still preserves the original human-reviewed claim,
    # so it can supply the historical base without inventing a new approval.
    reusing_v8_base = human_source.resolve() == previous_auto.resolve()
    if human_contract.get("evidence_policy") and not reusing_v8_base:
        raise ValueError("Expected an unchanged human base or the same verified v8 release")
    legacy = _read(previous_auto / "automatic-evidence.json")
    if legacy.get("version") != "ontology-contract-auto.v2":
        raise ValueError("Old automatic evidence version changed")
    sources_by_id: dict[str, dict] = {}
    results_by_id: dict[str, dict] = {}
    manifests: list[dict] = []
    for directory in runs:
        sources, results, manifest, summary = _read_run(directory)
        manifests.append({"run_id": directory.name, "manifest_sha256": sha256(directory / "manifest.json"),
                          "summary_sha256": sha256(directory / "metrics" / "summary.json"),
                          "failed_windows": summary.get("failures", 0),
                          "invalid_candidates": summary.get("invalid_candidates", 0)})
        for source in sources:
            previous = sources_by_id.setdefault(source["source_id"], source)
            if previous != source:
                raise ValueError("Source identity changed between extraction runs")
        for result in results:
            previous = results_by_id.setdefault(result["claim_id"], result)
            if previous != result:
                raise ValueError("Claim identity changed between extraction runs")
    if not manifests:
        raise ValueError("No frozen extraction runs")
    collection = chromadb.PersistentClient(path=str(chroma_path)).get_collection("lemkin_train_only_v2_shadow")
    if collection.count() != 21193:
        raise ValueError("Chroma v2 document count changed")
    passage_cache = {}
    for result in results_by_id.values():
        if result.get("decision") != "automatic_pass_candidate":
            continue
        source = sources_by_id[result["source_id"]]
        row_ids = source["chroma_ids"]
        missing = [row_id for row_id in row_ids if row_id not in passage_cache]
        for start in range(0, len(missing), 100):
            batch = collection.get(ids=missing[start:start + 100], include=["documents", "metadatas"])
            for row_id, document, metadata in zip(batch["ids"], batch["documents"], batch["metadatas"]):
                passage_cache[row_id] = (document, metadata)
        if set(row_ids) - set(passage_cache):
            raise ValueError("Missing mapped Chroma v2 rows")
        passage_ids = []
        for row_id in row_ids:
            document, metadata = passage_cache[row_id]
            if (metadata.get("split") != "train" or metadata.get("medium") != "blog"
                    or metadata.get("group_id") != source["group_id"]):
                raise ValueError("Chroma v2 row/source identity changed")
            if result["claim"]["quote"] in document:
                passage_ids.append(row_id)
        result["passage_chroma_ids"] = passage_ids
        result["passage_binding_status"] = "direct_passage" if passage_ids else "document_level_only"
    payload = {
        "version": "ontology-contract-auto.v4",
        "validation_scope": "automatic_contract_checks_not_human_approved",
        "validation_run_id": "+".join(item["run_id"] for item in manifests),
        "validator_version": V9_VERSION,
        "verifier_prompt_sha256": hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest(),
        "legacy_evidence": legacy,
        "sources": list(sources_by_id.values()),
        "results": list(results_by_id.values()),
        "publication_screen": {
            "version": ADVICE_SCREEN_VERSION,
            "code_sha256": sha256(ROOT / "research/ontology_advice_anchor.py"),
            "withheld_claims": screen_pass_candidates(list(results_by_id.values())),
        },
        "provenance": {"previous_release_sha256": sha256(previous_auto / "release-contract.json"),
                       "historical_base_reused_from_verified_v8": reusing_v8_base,
                       "extraction_runs": manifests,
                       "chroma_v2_sqlite_sha256": sha256(chroma_path / "chroma.sqlite3")},
        "limitations": [
            "Automatically checked claims are not human-approved or guaranteed true.",
            "Dataset-attributed article authorship is unverified unless separately admitted.",
            "Only a bounded subset of train-only articles was extracted, not all 21,193 passages.",
            "Failed windows and invalid candidates are retained in their experiment runs, not turned into claims.",
            "The conservative publication screen can withhold valid paraphrases; it is not a semantic truth proof.",
        ],
    }
    validated = validate_automatic_evidence(payload)
    mapping = expand_mapping(_read(human_source / "chroma-v2-mapping.json"), payload)
    canonical_automatic = {row["assertion_id"]: row for row in
                           expand_mapping({"assertions": [], "admitted_chroma_ids": []}, payload)["assertions"]}
    # The verified v8 mapping may contain older serialized copies of its
    # automatic rows. Rebind them to the canonical expansion of the new
    # evidence JSON so runtime JSON/DuckDB parity checks see identical rows.
    for index, row in enumerate(mapping["assertions"]):
        if row.get("validation_origin") == "automated":
            canonical = canonical_automatic.get(row["assertion_id"])
            if canonical is None:
                raise ValueError("Automatic mapping row missing from authoritative evidence")
            mapping["assertions"][index] = canonical
    if mapping["chroma"].get("collection") != "lemkin_train_only_v2_shadow":
        raise ValueError("New release is not bound to Chroma v2")
    if not mapping["assertions"]:
        raise ValueError("No eligible claims in the new evidence release")
    # Bind every released row to its source/version. Runtime rechecks these
    # bindings against the actual Chroma collection before any generation.
    bindings = {}
    human_snapshot = _read(human_source / "published-snapshot.json")["bundle"]["snapshot"]
    for document in human_snapshot["documents"]:
        provenance = document["provenance"]
        if len(provenance["group_ids"]) != 1:
            raise ValueError("Historical human source has ambiguous Chroma group")
        for row_id in provenance["row_ids"]:
            bindings[f"train_{row_id}"] = {"group_id": provenance["group_ids"][0], "split": "train"}
    for source in [*legacy["sources"], *sources_by_id.values()]:
        for row_id in source["chroma_ids"]:
            expected = {"group_id": source["group_id"], "split": "train"}
            if row_id in bindings and bindings[row_id] != expected:
                raise ValueError("Chroma row is bound to conflicting source versions")
            bindings[row_id] = expected
    if set(mapping["admitted_chroma_ids"]) - set(bindings):
        raise ValueError("Released mapping contains an unbound Chroma row")
    mapping["row_bindings"] = {row_id: bindings[row_id] for row_id in sorted(mapping["admitted_chroma_ids"])}

    out.mkdir(parents=True)
    for name in ("published-snapshot.json", "package-files.sha256", "published-evidence.duckdb"):
        shutil.copyfile(human_source / name, out / name)
    _write_new(out / "automatic-evidence.json", payload)
    _write_new(out / "chroma-v2-mapping.json", mapping)
    connection = duckdb.connect(str(out / "published-evidence.duckdb"))
    try:
        connection.execute("BEGIN TRANSACTION")
        if connection.execute("SELECT count(*) FROM automatic_evidence_archive").fetchone()[0] != 1:
            raise ValueError("Historical automation archive is not in its expected state")
        connection.execute("UPDATE automatic_evidence_archive SET payload_json=? WHERE id=1",
                           [json.dumps(payload, ensure_ascii=False)])
        # The portable v8 handoff already carries its automatic tables. This
        # transaction rebuilds them on the copied database for the new release;
        # the verified input archive and original human tables remain intact.
        for table in ("automatic_supports", "automatic_conflicts", "automatic_assertions", "automatic_sources"):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
        connection.execute("CREATE TABLE automatic_sources (source_id VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL)")
        connection.execute("CREATE TABLE automatic_assertions (assertion_id VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL)")
        connection.execute("CREATE TABLE automatic_supports (assertion_id VARCHAR PRIMARY KEY, source_id VARCHAR NOT NULL, start_offset INTEGER NOT NULL, end_offset INTEGER NOT NULL, quote VARCHAR NOT NULL)")
        connection.execute("CREATE TABLE automatic_conflicts (assertion_id VARCHAR PRIMARY KEY)")
        all_sources = {row["source_id"]: row for row in [*legacy["sources"], *sources_by_id.values()]}
        for source in all_sources.values():
            connection.execute("INSERT INTO automatic_sources VALUES (?, ?)",
                               [source["source_id"], json.dumps(source, ensure_ascii=False)])
        automatic_rows = canonical_automatic
        for row in automatic_rows.values():
            connection.execute("INSERT INTO automatic_assertions VALUES (?, ?)",
                               [row["assertion_id"], json.dumps(row, ensure_ascii=False)])
            connection.execute("INSERT INTO automatic_supports VALUES (?, ?, ?, ?, ?)",
                               [row["assertion_id"], row["document_id"], row["start"], row["end"], row["support_quote"]])
        for identifier in mapping["automatic_conflicts"]:
            connection.execute("INSERT INTO automatic_conflicts VALUES (?)", [identifier])
        for key, value in (("automatic_evidence_sha256", digest(payload)),
                           ("automatic_mapping_sha256", digest(mapping))):
            if connection.execute("SELECT count(*) FROM metadata WHERE key=?", [key]).fetchone()[0]:
                connection.execute("UPDATE metadata SET value=? WHERE key=?", [value, key])
            else:
                connection.execute("INSERT INTO metadata VALUES (?, ?)", [key, value])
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
        if archived != payload or stored != automatic_rows:
            raise ValueError("JSON/DuckDB evidence parity failed")
    finally:
        connection.close()
    files = {name: sha256(out / name) for name in (
        "published-evidence.duckdb", "published-snapshot.json", "package-files.sha256",
        "automatic-evidence.json", "chroma-v2-mapping.json")}
    release = {
        **human_contract,
        "release_id": "ontology-auto-" + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16],
        "files": files,
        "evidence_policy": "human_reviewed_v1_plus_automatic_checked_v4",
        "human_approved_claims": 1,
        "automatically_checked_claims": len(automatic_rows),
        "raw_automatic_pass_candidates": sum(row.get("decision") == "automatic_pass_candidate" for row in results_by_id.values()),
        "validated_after_passage_binding": len(validated),
        "withheld_by_publication_screen": len(payload["publication_screen"]["withheld_claims"]),
        "release_timestamp": datetime.now(timezone.utc).isoformat(),
        "limitations": payload["limitations"],
    }
    _write_new(out / "release-contract.json", release)
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human-source", type=Path, required=True)
    parser.add_argument("--previous-auto", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--chroma", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.human_source, args.previous_auto, args.runs, args.chroma, args.out), indent=2))
