import pymupdf
doc = pymupdf.open("docs/research/papers/[005] Li 2025 - Beyond Profile Deep Persona Simulation.pdf")
hits = []
for index, page in enumerate(doc):
    text = page.get_text()
    if any(token in text for token in ("APR", "CharLoRA", "perspective")):
        hits.append(index)
print("pages", len(doc), "hits", hits[:20])
path = __import__("pathlib").Path("research_campaign/raw/characterbot_method.txt")
chosen = hits[:8]
path.write_text("\n\n".join(f"--- page {i+1} ---\n" + doc[i].get_text() for i in chosen), encoding="utf-8")
