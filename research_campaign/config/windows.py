"""Write short windows around method phrases."""
from pathlib import Path
from pypdf import PdfReader

jobs = {
    "rags": (
        Path("research_campaign/papers/rags-to-style-2024.personalize-1.11.pdf"),
        ("cosine", "BM25", "retrieve", "prompt", "Wegmann", "k="),
    ),
    "chen": (
        Path("docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf"),
        ("Zero-Shot", "Few-Shot", "Tree-of-Thought", "prompt is", "Prompt:", "You are"),
    ),
    "konen": (
        Path("research_campaign/papers/konen-2024.findings-eacl.52.pdf"),
        ("style vector", "activation", "Equation", "layer", "coefficient", "mean"),
    ),
}
out = []
for name, (path, needles) in jobs.items():
    text = " ".join(" ".join((page.extract_text() or "") for page in PdfReader(str(path)).pages).split())
    out.append(f"\n#### {name}\n")
    for needle in needles:
        index = 0
        found = 0
        low = text.lower()
        key = needle.lower()
        while found < 2:
            index = low.find(key, index)
            if index < 0:
                if found == 0:
                    out.append(f"{needle}: ABSENT\n")
                break
            out.append(f"{needle}@{index}: {text[max(0, index-120):index+500]}\n\n")
            index += len(key)
            found += 1
Path("research_campaign/raw/windows.txt").write_text("".join(out), encoding="utf-8")
print(Path("research_campaign/raw/windows.txt").stat().st_size)
