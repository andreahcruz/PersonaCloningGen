import pymupdf
doc = pymupdf.open("docs/research/papers/[067] Ramu 2025 - StyleAdaptedLM.pdf")
text = "\n".join(page.get_text() for page in doc[:6])
__import__("pathlib").Path("research_campaign/raw/styleadapted_head.txt").write_text(text, encoding="utf-8")
print("pages", len(doc), "chars", len(text))
