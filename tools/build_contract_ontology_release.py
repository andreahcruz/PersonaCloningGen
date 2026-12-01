"""Publish a new, auditable automatic-eligibility release from recorded results.

The human-reviewed bundle is copied unchanged. Machine claims live in a
separate JSON archive and normalized DuckDB tables; no approval is forged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.ontology_publication import expand_mapping, validate_automatic_evidence
from research.ontology_validation import VERSION, VERIFY_PROMPT, digest
from tools.verify_ontology_release import sha256


def _read(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(source: Path, screening: Path, review: Path, out: Path) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite an ontology release")
    contract = _read(source / "release-contract.json")
    if contract.get("evidence_policy"):
        raise ValueError("Source must be the unchanged human-reviewed release")
    for name, expected in contract["files"].items():
        if sha256(source / name) != expected:
            raise ValueError(f"Human release artifact changed: {name}")
    manifest = _read(screening / "manifest.json")
    summary = _read(screening / "summary.json")
    result_paths = sorted((screening / "results").glob("*.json"))
    if (manifest.get("validator_version") != VERSION
            or manifest.get("experiment_id") != screening.name
            or sha256(screening / "sources.json") != manifest.get("source_catalog_sha256")
            or len(result_paths) != summary.get("claims")):
        raise ValueError("Recorded screening run is incomplete or changed")
    review_packet = _read(review / "cases.json")
    review_manifest = _read(review / "manifest.json")
    review_decisions = _read(review / "andrea-decisions-20261129.json")
    if sha256(review / "cases.json") != review_manifest.get("cases_sha256"):
        raise ValueError("Frozen human review packet changed")
    vetoes = [{"case_id": case["case_id"], "claim_id": case["claim_id"],
               "human_label": review_decisions["decisions"][case["case_id"]],
               "reviewer": review_decisions["reviewer"],
               "review_reference": review_decisions["review_reference"]}
              for case in review_packet["cases"]
              if review_decisions["decisions"][case["case_id"]] in {"reject", "unsure"}]
    payload = {
        "version": "ontology-contract-auto.v2",
        "validation_scope": "automatic_contract_checks_not_human_approved",
        "validation_run_id": screening.name,
        "validator_version": VERSION,
        "verifier_prompt_sha256": hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest(),
        "sources": _read(screening / "sources.json"),
        "results": [_read(path) for path in result_paths],
        "review_vetoes": vetoes,
        "provenance": {
            "screening_manifest_sha256": sha256(screening / "manifest.json"),
            "source_catalog_sha256": sha256(screening / "sources.json"),
            "result_files_sha256": {path.name: sha256(path) for path in result_paths},
            "review_packet_sha256": sha256(review / "cases.json"),
            "review_decisions_sha256": sha256(review / "andrea-decisions-20261129.json"),
        },
        "limitations": [
            "Automatically checked claims are not human-approved or guaranteed semantically true.",
            "The validator was developed using earlier reviewed examples; this release is not an independent quality estimate.",
            "Only admitted, question-relevant source material was extracted; the 21,193 passages are not all claims.",
        ],
    }
    validated = validate_automatic_evidence(payload)
    mapping = expand_mapping(_read(source / "chroma-v2-mapping.json"), payload)
    expected_count = summary.get("current_candidates")
    mapped_count = sum(row.get("validation_origin") == "automated" for row in mapping["assertions"])
    if not isinstance(expected_count, int) or expected_count < 1:
        raise ValueError("Screening contains no automatically checked claims to publish")
    if len(validated) != expected_count or mapped_count != expected_count:
        raise ValueError("Recorded screening and published claim counts differ")
    if mapping["chroma"].get("collection") != "lemkin_train_only_v2_shadow":
        raise ValueError("Mapping does not identify the verified Chroma v2 collection")
    bindings = {}
    human_snapshot = _read(source / "published-snapshot.json")["bundle"]["snapshot"]
    for document in human_snapshot["documents"]:
        provenance = document["provenance"]
        for row_id in provenance["row_ids"]:
            key = f"train_{row_id}"
            group_ids = provenance["group_ids"]
            if len(group_ids) != 1:
                raise ValueError("Human source has ambiguous Chroma group identity")
            bindings[key] = {"group_id": group_ids[0], "split": "train"}
    for row in payload["sources"]:
        for key in row["chroma_ids"]:
            expected = {"group_id": row["group_id"], "split": "train"}
            if key in bindings and bindings[key] != expected:
                raise ValueError("Chroma row mapped to conflicting source versions")
            bindings[key] = expected
    mapping["row_bindings"] = {key: bindings[key] for key in sorted(mapping["admitted_chroma_ids"])}
    out.mkdir(parents=True)
    for name in ("published-snapshot.json", "package-files.sha256"):
        shutil.copyfile(source / name, out / name)
    shutil.copyfile(source / "published-evidence.duckdb", out / "published-evidence.duckdb")
    _write(out / "automatic-evidence.json", payload)
    _write(out / "chroma-v2-mapping.json", mapping)
    connection = duckdb.connect(str(out / "published-evidence.duckdb"))
    try:
        connection.execute("BEGIN TRANSACTION")
        # The historical human snapshot carries one archival automation row.
        # Replace it only in this new copied release, never in the source.
        if connection.execute("SELECT count(*) FROM automatic_evidence_archive").fetchone()[0] != 1:
            raise ValueError("Historical automation archive has unexpected rows")
        connection.execute("UPDATE automatic_evidence_archive SET payload_json=? WHERE id=1",
                           [json.dumps(payload, ensure_ascii=False)])
        connection.execute("CREATE TABLE automatic_sources (source_id VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL)")
        connection.execute("CREATE TABLE automatic_assertions (assertion_id VARCHAR PRIMARY KEY, payload_json VARCHAR NOT NULL)")
        connection.execute("CREATE TABLE automatic_supports (assertion_id VARCHAR PRIMARY KEY, source_id VARCHAR NOT NULL, start_offset INTEGER NOT NULL, end_offset INTEGER NOT NULL, quote VARCHAR NOT NULL)")
        connection.execute("CREATE TABLE automatic_conflicts (assertion_id VARCHAR PRIMARY KEY)")
        for row in payload["sources"]:
            connection.execute("INSERT INTO automatic_sources VALUES (?, ?)", [row["source_id"], json.dumps(row, ensure_ascii=False)])
        for row in mapping["assertions"]:
            if row.get("validation_origin") != "automated":
                continue
            connection.execute("INSERT INTO automatic_assertions VALUES (?, ?)", [row["assertion_id"], json.dumps(row, ensure_ascii=False)])
            connection.execute("INSERT INTO automatic_supports VALUES (?, ?, ?, ?, ?)",
                               [row["assertion_id"], row["document_id"], row["start"], row["end"], row["support_quote"]])
        for identifier in mapping["automatic_conflicts"]:
            connection.execute("INSERT INTO automatic_conflicts VALUES (?)", [identifier])
        connection.execute("INSERT INTO metadata VALUES ('automatic_evidence_sha256', ?)", [digest(payload)])
        connection.execute("INSERT INTO metadata VALUES ('automatic_mapping_sha256', ?)", [digest(mapping)])
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    # Reopen read-only and compare the authoritative JSON to the stored archive.
    connection = duckdb.connect(str(out / "published-evidence.duckdb"), read_only=True)
    try:
        archived = json.loads(connection.execute("SELECT payload_json FROM automatic_evidence_archive WHERE id=1").fetchone()[0])
        rows = {row[0]: json.loads(row[1]) for row in connection.execute("SELECT * FROM automatic_assertions").fetchall()}
        expected = {row["assertion_id"]: row for row in mapping["assertions"] if row.get("validation_origin") == "automated"}
        if archived != payload or rows != expected:
            raise ValueError("JSON/DuckDB automatic evidence parity failed")
    finally:
        connection.close()
    names = ("published-evidence.duckdb", "published-snapshot.json", "package-files.sha256",
             "automatic-evidence.json", "chroma-v2-mapping.json")
    files = {name: sha256(out / name) for name in names}
    release = {
        **contract,
        "release_id": "ontology-auto-" + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16],
        "files": files,
        "evidence_policy": "human_reviewed_v1_plus_automatic_checked_v2",
        "human_approved_claims": 1,
        "automatically_checked_claims": len(expected),
        "limitations": payload["limitations"],
    }
    _write(out / "release-contract.json", release)
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--screening", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.screening, args.review, args.out), indent=2))
