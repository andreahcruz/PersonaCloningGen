# Ontology RAG code branch handoff

Branch: `codex/ontology-rag-candidate` (code only). This branch adds an
experimental fifth generation method to the existing React/FastAPI release.
Base Llama, PersonaRAG, direct QLoRA, and LightRAG remain separate. The
ontology path uses a dedicated Chroma v2 collection, eligible claim evidence,
the existing Relabel writer, a per-request audit record, and an explicit
insufficient-evidence response without a writer call. The UI labels human-
approved and development-screened evidence separately.

This branch is **not an AWS deployment**. The Chroma v2 snapshot, DuckDB
release, model binaries, `.env`, local experiment outputs, and downloaded
source material are deliberately absent from Git. The ontology radio option
must remain disabled until the separately staged release and Chroma package
verify on a candidate instance. The code does not fall back to the legacy
PersonaRAG index.

Current local research state: one human-approved claim and four opt-in,
post-hoc development-screened machine claims; real retrieval found evidence
for three of Kevin's 24 development questions. A later strict second pass
produced no new eligible claims. These are development diagnostics, not
independent validation or a five-method quality comparison. The 30-claim
target, final factual evaluation, and AWS candidate verification remain open.

Checks in the full local workspace (with separately staged artifacts):

```sh
python -m pytest -q
npm --prefix web test
npm --prefix web run build
```

Tests that require a local ontology release or calibration artifact skip
explicitly in a code-only clone; they run when those files are staged. The
latest full local run was 174 Python passed, 4 skipped; 23 frontend tests
passed, and the Next.js production build succeeded. Docker image build and
public candidate smoke have not been completed because local Docker was not
running. Do not promote the candidate from code tests alone.
