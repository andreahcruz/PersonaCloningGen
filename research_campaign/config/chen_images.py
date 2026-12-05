import pymupdf
doc = pymupdf.open("docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf")
for i, page in enumerate(doc):
    print("page", i + 1, "images", page.get_images(), "drawings", len(page.get_drawings()))
    types = {}
    for block in page.get_text("dict")["blocks"]:
        types[block["type"]] = types.get(block["type"], 0) + 1
    print("  block types", types)
