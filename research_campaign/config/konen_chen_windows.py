from pypdf import PdfReader
from pathlib import Path

def dump(path, needles):
    reader = PdfReader(path)
    print("FILE", path, "pages", len(reader.pages))
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        low = text.lower()
        if any(n in low for n in needles):
            print(f"\n--- page {i+1} ---")
            print(text[:2500])

dump("research_campaign/papers/konen-2024.findings-eacl.52.pdf", ["recorded layer", "training-free", "mean of", "activation"])
print("\n\n===== CHEN =====\n")
dump("docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf", ["fig. 1", "standard prompt", "table iv", "you are"])
