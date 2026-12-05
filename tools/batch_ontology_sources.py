"""Freeze selected articles into non-overlapping batches of at most 50."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def freeze(source: Path, out: Path, batch_size: int = 50) -> dict:
    if out.exists():
        raise ValueError("Refusing to overwrite frozen source batches")
    if not 1 <= batch_size <= 50:
        raise ValueError("Batch size must be between 1 and 50")
    rows = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len({row["source_id"] for row in rows}) != len(rows):
        raise ValueError("Selected sources are missing or duplicated")
    out.mkdir(parents=True)
    files = {}
    for index, start in enumerate(range(0, len(rows), batch_size), start=1):
        name = f"batch-{index:03d}.json"
        path = out / name
        path.write_text(json.dumps(rows[start:start + batch_size], ensure_ascii=False, indent=2) + "\n")
        files[name] = {"sources": len(rows[start:start + batch_size]),
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = {"selection_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "source_count": len(rows), "batch_size": batch_size, "files": files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=50)
    args = parser.parse_args()
    print(json.dumps(freeze(args.source, args.out, args.batch_size), indent=2))
