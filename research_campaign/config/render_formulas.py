import fitz
from pathlib import Path

out = Path("research_campaign/raw/renders")
out.mkdir(parents=True, exist_ok=True)

konen = fitz.open("research_campaign/papers/konen-2024.findings-eacl.52.pdf")
text = konen[4].get_text()
Path("research_campaign/raw/konen_page5.txt").write_text(text, encoding="utf-8")
print("KONEN PAGE5\n", text[:2200])

chen = fitz.open("docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf")
blob = []
for i, page in enumerate(chen):
    piece = page.get_text()
    blob.append(f"\n===== PAGE {i+1} =====\n{piece}")
    if "You are" in piece or "Prompt" in piece or "Fig" in piece:
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        pix.save(str(out / f"chen_p{i+1}.png"))
        print("saved chen", i + 1, "chars", len(piece))
Path("research_campaign/raw/chen_fitz.txt").write_text("".join(blob), encoding="utf-8")
print("chen pages", len(chen))
