"""Save first two pages of the papers the campaign names, plus an exact-phrase search."""
from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

ROOT = Path("docs/research/papers")
OUT = Path("research_campaign/raw/first_pages.txt")
PHRASES = (
    "Panza", "LongForm", "EDITORS", "AuthorMix", "GLASS", "DSPA",
    "PerFine", "CharLoRA", "Critique-Post-Edit", "style-eliciting",
    "Style-Eliciting", "Ontology-Grounded", "OG-RAG",
)
FOCUS_PREFIXES = ("[005]", "[027]", "[044]", "[046]", "[051]", "[059]", "[061]", "[062]", "[064]", "[081]")


def main() -> None:
    lines = []
    phrase_hits = {phrase: [] for phrase in PHRASES}
    for path in sorted(ROOT.glob("*.pdf")):
        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        full = "\n".join(pages)
        for phrase in PHRASES:
            if phrase in full:
                phrase_hits[phrase].append(path.name)
        if path.name.startswith(FOCUS_PREFIXES):
            excerpt = " ".join(" ".join(pages[:2]).split())
            lines.append(f"\n===== {path.name} pages={len(reader.pages)} =====\n{excerpt[:1800]}\n")
    lines.append("\n===== PHRASE HITS =====\n")
    for phrase, names in phrase_hits.items():
        lines.append(f"{phrase}: {names or 'NONE'}\n")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(lines), encoding="utf-8")
    print("wrote", OUT, "chars", OUT.stat().st_size)


if __name__ == "__main__":
    main()
