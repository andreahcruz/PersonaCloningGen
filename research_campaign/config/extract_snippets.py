"""Pull short windows around method-critical phrases. Does not print whole papers."""
from pathlib import Path
from pypdf import PdfReader

jobs = [
    ("docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf", ("Tree-of-Thought", "Prompt 1", "zero-shot", "instruction")),
    ("docs/research/papers/[005] Li 2025 - Beyond Profile Deep Persona Simulation.pdf", ("CharLoRA", "APR", "paraphrase")),
    ("docs/research/papers/[062] Neelakanteswara 2024 - RAGs to Style.pdf", ("embedding", "Wegmann", "k =", "Flan")),
    ("docs/research/papers/[007] Minaee 2024 - Large Language Models Survey.pdf", ("LongForm",)),
    ("docs/research/papers/[037] Dettmers 2023 - QLoRA.pdf", ("LongForm",)),
    ("docs/research/papers/[117] Zhang 2025 A Survey of Graph Retrieval-Augmented Generation for Customized LLMs.pdf", ("OG-RAG",)),
]
out = []
for path, needles in jobs:
    reader = PdfReader(path)
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    flat = " ".join(text.split())
    out.append(f"\n===== {Path(path).name} =====\n")
    for needle in needles:
        index = flat.find(needle)
        if index < 0:
            out.append(f"{needle}: ABSENT\n")
            continue
        start = max(0, index - 180)
        out.append(f"{needle}: ...{flat[start:index + 420]}...\n\n")
Path("research_campaign/raw/snippets.txt").write_text("".join(out), encoding="utf-8")
print("chars", Path("research_campaign/raw/snippets.txt").stat().st_size)
