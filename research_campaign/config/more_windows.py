from pathlib import Path
from pypdf import PdfReader

def flat(path):
    return " ".join(" ".join((p.extract_text() or "") for p in PdfReader(str(path)).pages).split())

text = flat("docs/research/papers/[059] Chen 2024 - Prompts Guide LLMs Imitating Language Style.pdf")
for key in ("Table IV", "standard prompt", "instruction element", "four elements", "imitate"):
    i = text.lower().find(key.lower())
    print("\n##", key, i)
    if i >= 0:
        print(text[i:i+900])

konen = flat("research_campaign/papers/konen-2024.findings-eacl.52.pdf")
for key in ("training-free", "positive examples", "h_l", "activation addition", "Eq. 1", "equation (1)"):
    i = konen.lower().find(key.lower())
    print("\n## konen", key, i)
    if i >= 0:
        print(konen[max(0,i-80):i+700])
