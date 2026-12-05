import pymupdf
doc = pymupdf.open("research_campaign/papers/panza-nicolicioiu26a.pdf")
text = "\n".join(page.get_text() for page in doc)
__import__("pathlib").Path("research_campaign/raw/panza_text.txt").write_text(text, encoding="utf-8")
low = text.lower()
for needle in ("we prompt", "summar", "subject", "instruction", "template", "given a short"):
    print(needle, low.find(needle))
