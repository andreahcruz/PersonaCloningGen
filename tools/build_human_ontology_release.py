"""Derive a human-only local release from the archived reviewed evidence.

The old experimental release stays byte-for-byte intact. Its DuckDB bundle
contains the human-reviewed claim; only the separately calibrated automatic
extension is excluded from this local verification artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.verify_ontology_release import sha256


def build(source: Path, out: Path):
    if out.exists():
        raise ValueError("Refusing to overwrite an ontology release")
    prior = json.loads((source / "release-contract.json").read_text())
    mapping = json.loads((source / "chroma-v2-mapping.json").read_text())
    rows = [row for row in mapping["assertions"] if row.get("validation_origin") != "automated"]
    if len(rows) != 1 or not rows[0]["assertion_id"].startswith("assertion:"):
        raise ValueError("Expected the single reviewed assertion in the prior release")
    out.mkdir(parents=True)
    for name in ("published-evidence.duckdb", "published-snapshot.json", "package-files.sha256"):
        if sha256(source / name) != prior["files"][name]:
            raise ValueError(f"Prior release artifact changed: {name}")
        shutil.copyfile(source / name, out / name)
    mapping["assertions"] = rows
    (out / "chroma-v2-mapping.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + "\n")
    files = {name: sha256(out / name) for name in (
        "published-evidence.duckdb", "published-snapshot.json", "package-files.sha256", "chroma-v2-mapping.json"
    )}
    contract = {**prior, "release_id": "ontology-human-local-" + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16],
                "files": files, "limitations": ["One human-reviewed assertion; narrow local runtime verification only."]}
    (out / "release-contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n")
    return contract


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.out), indent=2))
