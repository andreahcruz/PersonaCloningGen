"""Extract method-bearing pages from the newly downloaded PDFs and the local Chen paper."""
from pathlib import Path
from pypdf import PdfReader

jobs = [
    Path("research_campaign/papers/rags-to-style-2024.personalize-1.11.pdf"),
    Path("research_campaign/papers/panza-nicolicioiu26a.pdf"),
    Path("research_campaign/papers/wnut-2026.wnut-1.17.pdf"),
    Path("docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf"),
    Path("research_campaign/papers/konen-2024.findings-eacl.52.pdf"),
]
out = Path("research_campaign/raw/method_pages.txt")
chunks = []
for path in jobs:
    reader = PdfReader(str(path))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    flat = " ".join(text.split())
    chunks.append(f"\n\n######## {path.name} pages={len(reader.pages)} chars={len(flat)}\n")
    chunks.append(flat[:7000])
    chunks.append("\n---TAIL---\n")
    chunks.append(flat[-2500:])
out.write_text("".join(chunks), encoding="utf-8")
print(out.stat().st_size)
