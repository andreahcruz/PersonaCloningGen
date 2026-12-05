"""First two pages of the named local PDFs only."""
from pathlib import Path
from pypdf import PdfReader

names = [
    "[005] Li 2025 - Beyond Profile Deep Persona Simulation.pdf",
    "[027] Liu 2024 - LLMs + Persona-Plug.pdf",
    "[044] Zerhoudi 2024 - PersonaRAG.pdf",
    "[046] Wu 2025 - Long Text Style Transfer Dual-Layered.pdf",
    "[051] Miralles-Gonzalez 2025 - LLM One-Shot Style Transfer.pdf",
    "[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf",
    "[061] Konen 2024 - Style Vectors Steering LLMs.pdf",
    "[062] Neelakanteswara 2024 - RAGs to Style.pdf",
    "[064] Zhang 2025 - Personalized Text Contrastive Activation.pdf",
    "[081] Liu 2024 - Authorship Style Transfer Policy Optimization.pdf",
]
out = Path("research_campaign/raw/named_first_pages.txt")
chunks = []
root = Path("docs/research/papers")
for name in names:
    reader = PdfReader(str(root / name))
    text = " ".join(((reader.pages[0].extract_text() or "") + "\n" + (reader.pages[1].extract_text() or "")).split())
    chunks.append(f"\n===== {name} pages={len(reader.pages)} =====\n{text[:2200]}\n")
out.write_text("".join(chunks), encoding="utf-8")
print("wrote", out.stat().st_size)
