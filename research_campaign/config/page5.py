from pypdf import PdfReader
reader = PdfReader("research_campaign/papers/konen-2024.findings-eacl.52.pdf")
print((reader.pages[4].extract_text() or "")[:1800])
print("---CHEN IMAGES---")
chen = PdfReader("docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf")
for i, page in enumerate(chen.pages):
    resources = page.get("/Resources") or {}
    xobj = resources.get("/XObject")
    n = len(xobj) if xobj else 0
    text = (page.extract_text() or "")[:180].replace("\n", " ")
    print(i + 1, "xobj", n, text)
