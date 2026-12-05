"""Hash acquired PDFs and print short method windows. Does not execute paper code."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pypdf import PdfReader

PAPERS = Path("research_campaign/papers")
OUT = Path("research_campaign/raw/acquisition_skim.txt")
KEYS = (
    "we propose",
    "our method",
    "training",
    "steering",
    "lora",
    "prompt",
    "retrieval",
    "dataset",
    "objective",
)


def windows(text: str, needle: str, width: int = 500) -> list[str]:
    found = []
    start = 0
    lower = text.lower()
    target = needle.lower()
    while len(found) < 2:
        index = lower.find(target, start)
        if index < 0:
            break
        found.append(text[max(0, index - 120): index + width].replace("\n", " "))
        start = index + len(target)
    return found


def main() -> None:
    rows = []
    chunks = []
    for path in sorted(PAPERS.glob("*")):
        if path.suffix.lower() not in {".pdf", ".html", ".md", ".json"}:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        record = {"file": path.name, "bytes": path.stat().st_size, "sha256": digest}
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            record["pages"] = len(reader.pages)
            text = "\n".join((page.extract_text() or "") for page in reader.pages[:4])
            record["first"] = " ".join(text.split())[:700]
            chunks.append(f"\n## {path.name} pages={record['pages']} sha={digest[:16]}\n{record['first']}\n")
            full = "\n".join((page.extract_text() or "") for page in reader.pages)
            for key in KEYS:
                hits = windows(full, key)
                if hits:
                    chunks.append(f"[{key}] {hits[0]}\n")
        rows.append(record)
        print(path.name, path.stat().st_size, digest[:16], flush=True)
    OUT.write_text("".join(chunks), encoding="utf-8")
    Path("research_campaign/raw/acquisition_hashes.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
