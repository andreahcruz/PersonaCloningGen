"""First-page identity scan. Prints titles and keyword hits, not full papers."""
from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path("docs/research/papers")
NEEDLES = (
    "panza", "longform", "editors", "authormix", "author mix", "glass", "dspa",
    "logic", "perfine", "eliciting", "charlora", "critique-post", "critique post",
    "ontology", "style vector", "stylevector",
)
FOCUS = ("005", "027", "039", "044", "046", "051", "059", "061", "062", "064", "067", "076", "081", "082", "091", "113")


def page_text(path: Path, pages: int = 1) -> str:
    reader = PdfReader(str(path))
    chunks = []
    for index, page in enumerate(reader.pages[:pages]):
        chunks.append(page.extract_text() or "")
    return "\n".join(chunks)


def main() -> None:
    hits = []
    for path in sorted(ROOT.glob("*.pdf")):
        try:
            text = page_text(path, 1)
        except Exception as exc:
            print("FAIL", path.name, type(exc).__name__)
            continue
        low = text.lower()
        found = [needle for needle in NEEDLES if needle in low]
        number = path.name[1:4]
        if found or number in FOCUS:
            first = " ".join(text.split())[:500]
            print("---", path.name)
            print(first)
            if found:
                print("NEEDLES", ", ".join(found))
            hits.append((path.name, found))
    print("SCANNED", len(list(ROOT.glob('*.pdf'))))
    print("NEEDLE_FILES", sum(1 for _, found in hits if found))


if __name__ == "__main__":
    main()
