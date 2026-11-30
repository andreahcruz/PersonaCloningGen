"""Build a distinct experimental release from the reviewed human-only release.

This permits post-hoc development-screened claims, but deliberately does not
describe them as independently calibrated or human-approved publication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.ontology_publication import expand_mapping
from research.ontology_validation import VERSION, VERIFY_PROMPT
from tools.verify_ontology_release import sha256


def read(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(source: Path, screening: Path, review: Path, out: Path) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite an ontology release")
    contract = read(source / "release-contract.json")
    for name, expected in contract["files"].items():
        if sha256(source / name) != expected:
            raise ValueError(f"Human release artifact changed: {name}")
    manifest = read(screening / "manifest.json")
    if manifest["validator_version"] != VERSION or manifest["experiment_id"] != screening.name:
        raise ValueError("Screening run identity changed")
    if sha256(screening / "sources.json") != manifest["source_catalog_sha256"]:
        raise ValueError("Screening source catalogue changed")
    packet = read(review / "cases.json")
    decisions = read(review / "andrea-decisions-20261129.json")
    if sha256(review / "cases.json") != read(review / "manifest.json")["cases_sha256"]:
        raise ValueError("Frozen review packet changed")
    cases = []
    for case in packet["cases"]:
        case = dict(case)
        case["human_label"] = decisions["decisions"][case["case_id"]]
        case["reviewer"] = decisions["reviewer"]
        case["review_reference"] = decisions["review_reference"]
        cases.append(case)
    paths = sorted((screening / "results").glob("*.json"))
    results = [read(path) for path in paths]
    payload = {
        "version": "ontology-development-evidence.v1",
        "validation_scope": "post_hoc_development_screening_not_independent",
        "validation_run_id": manifest["experiment_id"],
        "validator_version": VERSION,
        "verifier_prompt_sha256": hashlib.sha256(VERIFY_PROMPT.encode()).hexdigest(),
        "sources": read(screening / "sources.json"),
        "results": results,
        "review_cases": cases,
        "provenance": {
            "screening_manifest_sha256": sha256(screening / "manifest.json"),
            "review_packet_sha256": sha256(review / "cases.json"),
            "review_decisions_sha256": sha256(review / "andrea-decisions-20261129.json"),
            "result_files_sha256": {path.name: sha256(path) for path in paths},
        },
        "limitations": [
            "Validator rules were revised after these same eight labels; this is not independent calibration.",
            "Automatic claims are experimental and are not human-approved assertions.",
            "Exact quote matching and model verification do not prove factual correctness.",
        ],
    }
    mapping = expand_mapping(read(source / "chroma-v2-mapping.json"), payload)
    if sum(row.get("validation_origin") == "automated" for row in mapping["assertions"]) != 4:
        raise ValueError("Expected four distinct development-screened claims")
    out.mkdir(parents=True)
    for name in ("published-evidence.duckdb", "published-snapshot.json", "package-files.sha256"):
        shutil.copyfile(source / name, out / name)
    write(out / "automatic-evidence.json", payload)
    write(out / "chroma-v2-mapping.json", mapping)
    names = ("published-evidence.duckdb", "published-snapshot.json", "package-files.sha256",
             "automatic-evidence.json", "chroma-v2-mapping.json")
    files = {name: sha256(out / name) for name in names}
    release = {
        **contract,
        "release_id": "ontology-development-" + hashlib.sha256(
            json.dumps(files, sort_keys=True).encode()).hexdigest()[:16],
        "files": files,
        "evidence_policy": "human_approved_plus_development_screened_experimental",
        "human_approved_claims": 1,
        "development_screened_claims": 4,
        "limitations": payload["limitations"],
    }
    write(out / "release-contract.json", release)
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--screening", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.screening, args.review, args.out), indent=2))
