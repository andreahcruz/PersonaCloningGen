import pymupdf
doc = pymupdf.open("docs/research/papers/[005] Li 2025 - Beyond Profile Deep Persona Simulation.pdf")
path = __import__("pathlib").Path("research_campaign/raw/characterbot_appendix.txt")
path.write_text("\n\n".join(f"--- page {i+1} ---\n" + doc[i].get_text() for i in range(14, len(doc))), encoding="utf-8")
print("wrote", len(doc) - 14)
