"""Verify an immutable ontology release and the Chroma v2 source package."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

from backend.ontology import EXPECTED_COLLECTION, EXPECTED_DIMENSION, EXPECTED_DOCUMENTS


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def verify(release: Path, package: Path) -> dict:
    contract = json.loads((release / "release-contract.json").read_text(encoding="utf-8"))
    if contract.get("version") != "ontology-release.v1":
        raise ValueError("Unsupported ontology release contract")
    for name, expected in contract["files"].items():
        if Path(name).name != name or sha256(release / name) != expected:
            raise ValueError(f"Ontology release artifact mismatch: {name}")
    checksums = (package / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    if not checksums:
        raise ValueError("Chroma v2 package has no checksum inventory")
    for line in checksums:
        expected, name = line.split(maxsplit=1)
        path = (package / name).resolve()
        if package.resolve() not in path.parents or sha256(path) != expected:
            raise ValueError(f"Chroma v2 package checksum mismatch: {name}")
    db = package / "chroma" / "chroma.sqlite3"
    connection = sqlite3.connect(f"file:{db.resolve()}?mode=ro", uri=True)
    try:
        row = connection.execute("SELECT id, dimension FROM collections WHERE name=?", (EXPECTED_COLLECTION,)).fetchone()
        if not row or row[1] != EXPECTED_DIMENSION:
            raise ValueError("Chroma collection identity or dimensions do not match")
        segment_ids = [entry[0] for entry in connection.execute("SELECT id FROM segments WHERE collection=?", (row[0],))]
        if not segment_ids:
            raise ValueError("Chroma collection has no segments")
        count = connection.execute(
            f"SELECT COUNT(*) FROM embeddings WHERE segment_id IN ({','.join('?' for _ in segment_ids)})", segment_ids
        ).fetchone()[0]
        if count != EXPECTED_DOCUMENTS:
            raise ValueError(f"Chroma collection has {count} rows, expected {EXPECTED_DOCUMENTS}")
    finally:
        connection.close()
    return {"release_id": contract["release_id"], "release_contract_sha256": sha256(release / "release-contract.json"),
            "package_checksums_sha256": sha256(package / "SHA256SUMS.txt"), "collection": EXPECTED_COLLECTION,
            "documents": count, "dimensions": EXPECTED_DIMENSION, "package_file_count": len(checksums)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.release, arguments.package), indent=2))
