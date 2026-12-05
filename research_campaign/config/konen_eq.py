import pymupdf
doc = pymupdf.open("research_campaign/papers/konen-2024.findings-eacl.52.pdf")
for i, page in enumerate(doc):
    text = page.get_text()
    if "activation-based" in text.lower() or "Eq. 5" in text or "v(i)" in text or "S\\s" in text:
        print("PAGE", i + 1, "len", len(text))
# print the tail of page 4 (index 3)
print("---TAIL PAGE 4---")
print(doc[3].get_text()[-1800:])
print("---HEAD PAGE 5 blocks---")
page = doc[4]
for block in page.get_text("dict")["blocks"][:6]:
    if block.get("type") == 0:
        line = " ".join(span["text"] for line in block["lines"] for span in line["spans"])
        print(line[:400])
    else:
        print("IMAGE", block.get("bbox"))
