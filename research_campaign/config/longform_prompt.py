import pymupdf
doc = pymupdf.open("research_campaign/papers/longform-2024.findings-emnlp.414.pdf")
text = "\n".join(page.get_text() for page in doc)
Path = __import__("pathlib").Path
Path("research_campaign/raw/longform_text.txt").write_text(text, encoding="utf-8")
for needle in ("template", "Instruction:", "reverse", "Write an instruction", "prompt"):
    idx = text.lower().find(needle.lower())
    print(needle, idx)
print("---WINDOW---")
i = text.lower().find("template")
print(text[max(0,i-400):i+1200] if i>=0 else "none")
