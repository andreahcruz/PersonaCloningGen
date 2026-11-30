# Ontology RAG v8: reproducible development status (2026-11-29)

This is a **development** result, not a held-out five-method benchmark or an
AWS release. Kevin's 24 questions point to source articles already present in
the training/retrieval corpus. No reviewed reference answers exist for them.

## What is implemented and verified

- The fifth FastAPI method and React selector are integrated. The new
  `/api/ontology/status` relay maps to the backend's actual `/health/ontology`
  route. Base Llama, PersonaRAG, direct QLoRA, and LightRAG remain separate.
- Chroma v2 (21,193 rows, 768 dimensions), frozen source identities, DuckDB,
  embedding digest, and Relabel writer digest verified locally. The ontology
  retriever has no legacy-corpus fallback. Its writer receives only eligible
  passage-supported claims and an evidence sidecar.
- All 24 admitted sources were processed in the bounded extraction run:
  **69 extracted candidates**, **4 v8 tentative automatic passes**, **65
  review-required**, **0 newly machine-published claims**. The existing release
  contains **1 separately human-approved claim**. These counts are not 69
  independent verified facts; overlap and uncertainty remain.
- Andrea's V7 calibration decisions were recorded by exact claim ID: 4 accept,
  4 reject. Four previously automatic-passing rejected examples are now
  demoted by the v8 screening rules. The post-hoc score is 4 TP, 0 FP, 4 TN,
  0 FN on those same eight cases. Since the rules were revised after seeing
  those labels, that is **development replay**, not independent calibration or
  a basis to claim a 100% real-world precision rate.
- The real local retrieval preflight found eligible ontology evidence for
  **1/24** development questions. The API's format-aware evidence floor now
  refuses long-form generation from a single short claim. Across all 24 blog
  requests: **0 drafts, 24 explicit insufficient-evidence responses, 0 errors,
  0 writer calls**. Median API wall time was **0.188 s** for these refusals;
  this is not generation latency. The 1-question ontology-evidence subset also
  refused because a blog requires three eligible claims. An X smoke on the
  approved topic generated a 24-word draft with passing deterministic format
  checks; sentence-level faithfulness has not been adjudicated.
- Backend: **169 passed, 4 skipped**. Frontend: **23 passed** and the production
  build completed with the ontology status relay present. A live local
  Next.js → FastAPI relay smoke verified `/api/ontology/status` shows 21,193
  documents and `/api/generate` preserves an unsupported-topic refusal
  (`EXP-20261129-014-ontology-web-relay-v8`).

## Requested five-method metrics

| Metric | Complete 24-question set | One-question ontology-evidence subset |
|---|---|---|
| Ontology retrieval evidence coverage | 1/24 | 1/1 |
| Ontology blog answer coverage | 0/24 | 0/1 |
| Ontology explicit refusal rate | 24/24 | 1/1 |
| Ontology request failures | 0/24 | 0/1 |
| Ontology median refusal latency | 0.188 s | Recorded in raw question result |
| Correctness, source faithfulness, citation accuracy, unsupported-claim rate | Not scored: no drafts/reference answers | Not scored: no draft/reference answer |
| Base Llama, PersonaRAG, QLoRA, LightRAG result rows | Not run on one common runtime | Not run on one common runtime |
| External API cost | $0 for local Ollama calls; compute cost not measured | Same |

Do not turn missing scores into zeroes or omit unanswered questions. The
prepared five-method capture runner retains every request and error, but a
valid comparison still needs one runtime containing all five method versions,
source/reference adjudication, and measured outputs. The local Docker daemon
was unavailable; the legacy PersonaRAG index was not in this isolated checkout.
Running four methods on a different deployed revision and comparing them with
local ontology output would not be a controlled five-method experiment.

## Reproduction

From the isolated integration checkout, with the existing test venv and local
Ollama models:

```sh
/private/tmp/298p-ontology-rag-test-venv/bin/python -m pytest -q
cd web && npm ci --offline --no-audit --no-fund && npm test && npm run build
```

The frozen decision replay and deterministic rescreen are in
`experiments/EXP-20261129-008-ontology-v7-human-decisions` and
`experiments/EXP-20261129-009-ontology-v8-rescreen`. Real Chroma/Ollama results
are in `experiments/EXP-20261129-010-ontology-dev-coverage`,
`EXP-20261129-012-ontology-dev-api-v8`, and
`EXP-20261129-013-ontology-x-smoke-v8`, and
`EXP-20261129-014-ontology-web-relay-v8`. The development question contract is
`artifacts/ontology-development-evaluation-20261129/questions.json`; the
original question source is recorded by SHA-256 there. These artifacts must
remain versioned; do not overwrite them with a later run.

## Remaining limitations and next release gate

The 30-claim target is not met. New automatic claims are not released because
the independent calibration gate is not satisfied; relaxing that gate to hit a
count would hide the observed V7 false-pass rate. A final comparison and AWS
release have **not** happened. Before public promotion: accumulate enough
source-supported claims under a frozen v8 policy, run all five methods on one
candidate runtime, adjudicate factual metrics against source evidence, and
verify the public app path. No additional source or calibration review has been
requested of Andrea in this run.

## Subsequent experimental development release (2026-11-29)

An **opt-in, separate local release** was built at
`artifacts/ontology-development-release-v8-20261129`. It does not replace the
human-only artifact above. It contains one human-approved claim and four
development-screened machine claims. The four v8 passes are the four examples
Andrea accepted in the eight-case V7 review; the validator was revised using
those same labels. Thus this is **post-hoc development screening, not an
independent validation estimate**. The release contract and API evidence pack
carry validation origin and scope; rejected cases remain vetoed. A changed
source, claim, verifier identity, semantic verdict, or release checksum fails
closed. No human publication approval is inferred from a calibration label.

The release and original Chroma v2 package passed checksum/collection checks.
Real local Chroma-to-FastAPI retrieval found an eligible claim for **3/24**
development questions; **21/24** had insufficient ontology evidence. These are
retrieval-coverage diagnostics, not answer-quality scores. The X-post smoke
selected a development-screened claim and called the existing Relabel writer;
an unsupported baking question refused without a writer call. The X draft
ended normally but copied a long source span and added an unsupported detail,
so it is **not a passing factual demonstration**. Its `#1` ordinal was
incorrectly flagged as a hashtag by the old deterministic check; that check
now distinguishes numeric ranks from hashtags. The saved smoke retains the
original warning and output.

Local evidence: `experiments/EXP-20261129-017-ontology-development-coverage`
and `experiments/EXP-20261129-019-ontology-development-x-smoke`.
Current checks: **172 Python tests passed, 4 skipped; 23 frontend tests passed;
Next.js production build passed**. The five-method comparison and AWS candidate
deployment have not been run. Correctness, faithfulness, and citation accuracy
remain unscored without reference adjudication; no automatic metric should be
presented as a human factuality judgment.

To rebuild this separate artifact without overwriting the reviewed release,
run `tools/build_development_ontology_release.py` with its four required path
arguments: the human-only source release, the v8 rescreen experiment, the V7
review packet, and a new output directory.
