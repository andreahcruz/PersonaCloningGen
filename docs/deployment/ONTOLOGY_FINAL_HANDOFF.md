# Ontology RAG: local release status and candidate handoff

Status as of 2026-12-01: **code tested locally; not ready to promote as a quality-verified public release.** Andrea owns AWS staging. This handoff does not create, modify, or promote AWS resources.

## What is implemented

The experimental fifth method searches Kevin's unchanged Chroma v2 passage index, expands matching rows to eligible claims in a separate DuckDB release, applies evidence constraints, and writes with the existing Relabel GGUF. It returns an evidence pack with the actual supporting span, URL, retrieval rank, and human/automatic validation origin. If too few passage-supported claims fit the selected format, it returns `insufficient_evidence` without a writer call. The prior four methods and LightRAG graph remain separate.

The published release is `artifacts/ontology-contract-auto-v3-20261201`: 24 admitted source articles, one human-approved assertion, four automatically checked assertions, and no claim-vector index. Automatically checked means structural and model-assisted checks, **not** human-verified factual truth. A second bounded pass over all 24 admitted sources proposed 50 candidates, but the conservative merge found zero additional safe passes; its 49 review-required candidates were not published. See `EXP-20261201-008` and `EXP-20261201-009`.

The ontology-only draft screen withholds incomplete outputs, format failures, unbound numbers, some generalized or causal additions, and drafts rejected by a pinned base-Llama verifier. The raw writer output remains in the audit. The screen is provisional, not a factuality guarantee. A real local CRM draft initially false-passed; the regression is now covered by a deterministic test, and the repeated draft was withheld (`EXP-20261201-013` and `EXP-20261201-014`).

## Verified locally

The untouched package `/Users/andreah/Downloads/chroma-v2-snapshot-20261005` verifies against the release contract: collection `lemkin_train_only_v2_shadow`, 21,193 documents, 768 dimensions, and package checksums. Runtime smoke uses a **copy** of that package, never the original Downloads directory. Real Chroma → claim → Relabel → API requests succeeded at the transport level; an unsupported topic refused in all four formats with empty drafts. The supported pricing and CRM X drafts were withheld for unbound assertions. This is a successful fail-closed behavior, **not** a successful supported draft.

The registered 24-question development coverage run in `EXP-20261201-012` found some eligible evidence for 3/24 questions, sufficient evidence for 0/24 at the format-aware floor, and 24/24 insufficient retrieval results. The five-arm quality comparison has **not** run: the local PersonaRAG and LightRAG runtime stores are not staged. Do not substitute invented scores. Kevin's 30 gold questions are kept separate; their reference prose has not been independently evidence-adjudicated, so an automated judge's future scores are provisional.

Final local automated checks: 212 backend tests passed (4 skipped), 24 frontend tests passed, and `npm --prefix web run build` passed. The backend, frontend, evaluation capture, scoring, and smoke paths have test coverage; the packaging script is exercised as a release step below. Repeat these checks after any new commit or artifact change.

## Local reproduction

Run from the integration checkout. Do not copy the original Chroma files into a live directory or modify them in place.

```sh
/private/tmp/298p-ontology-rag-test-venv/bin/python -m tools.verify_ontology_release \
  --release artifacts/ontology-contract-auto-v3-20261201 \
  --package /Users/andreah/Downloads/chroma-v2-snapshot-20261005

/private/tmp/298p-ontology-rag-test-venv/bin/python -m pytest -q
npm --prefix web test
npm --prefix web run build
```

To repeat the local runtime smoke, launch a private Chroma server on a verified **copy** of the package, then use `tools.smoke_contract_ontology_local.py` with a new `experiments/EXP-*` output directory. The script refuses to overwrite a prior run and records manifest, health, raw responses, evidence, and audits. A nonzero exit status means no supported draft passed the screen; inspect the recorded reason rather than treating HTTP 200 as acceptance.

To collect a real five-method comparison **after all five runtime dependencies are available**, use one frozen dataset per run:

```sh
python -m tools.evaluate_five_methods --base-url http://127.0.0.1:8000 \
  --dataset artifacts/ontology-development-evaluation-20261129/questions.json \
  --release-contract artifacts/ontology-contract-auto-v3-20261201/release-contract.json \
  --out experiments/EXP-NEW-five-method-development

python -m tools.evaluate_five_methods --base-url http://127.0.0.1:8000 \
  --dataset artifacts/ontology-gold-evaluation-20261201/questions.json \
  --release-contract artifacts/ontology-contract-auto-v3-20261201/release-contract.json \
  --out experiments/EXP-NEW-five-method-gold
```

The capture runner retains every answer, refusal, withheld draft, error, and timeout, plus measured latency and Ollama token usage when returned. Never infer API charges or token counts that were not measured. `tools.score_five_methods` can produce method-label-blinded **provisional** automated correctness/source-support/citation judgments from a completed capture; it records model digest, prompt, raw verdicts, uncertainty, and all-question plus ontology-supported-subset denominators. No-source methods' source-faithfulness is N/A. The scorer does not make gold reference prose human-adjudicated.

## Candidate staging (Andrea)

1. Confirm the project's selected Region in AWS Settings. Use a separate candidate EC2 instance based on the known-good rollback image. Keep the existing demo and rollback intact. Use an encrypted root volume with enough space, IMDSv2 required, and a private security posture: public Caddy only; Ollama, both Chroma services, DuckDB, and Airflow have no public ports. Beware burstable-CPU credit costs on a long five-arm run.
2. Transfer the tested code bundle, versioned evidence release, and the **separately verified** Chroma v2 package. Do not transfer the legacy Chroma as ontology data. Verify every checksum before seeding a new ontology volume. Keep the release mounted read-only, and set `ONTOLOGY_RELEASE_DIR` and `ONTOLOGY_SNAPSHOT_DIR` to the staged paths. Enable `ONTOLOGY_RAG_ENABLED=true` only after `/health/ontology` verifies the release, model digests, collection, row count, dimension, and seed marker. LightRAG still requires its own graph package and separate health check.
3. Start only the candidate's ontology profile/backend/web/public-web; do not rebuild embeddings or fine-tune. Check `/healthz`, `/health/dependencies`, `/health/ontology`, `/api/ontology/status`, and `/api/persona` through the public path. Verify Caddy does not expose private service ports.
4. Request an unsupported topic and confirm no draft/no writer call. Request an eligible topic, inspect the evidence quote and automated/human label, then inspect the draft-screen status and raw audit. Exercise the other four methods and all formats. A `validation_failed` response is **not** a successful demo draft.
5. Keep the candidate unpromoted unless a supported draft passes format and evidence checks and the comparison run is complete enough to report honest denominators. If the release remains 0/24 sufficiently covered, the candidate can still be presented as an experimental fail-closed prototype, but not as a competitive answer-coverage result. Preserve the previous instance and image through the demo.

The release bundle is created only from a committed, tested integration revision using `tools.package_ontology_handoff`. It inventories the Chroma package checksum but does not copy its large database or model binaries. Never copy `.env`, AWS credentials, or local Python environments into the bundle.

## Remaining limitations

- Five eligible claims are far too few for broad comparison. The rejected/uncertain extraction candidates should not be promoted merely to reach a count. More source-grounded claims or a better extractor/validator are future work.
- A model verifier can accept plausible but unsupported prose. The deterministic regression screen catches known patterns; it is not exhaustive. Report both false passes and withheld drafts.
- The 24-question set guided extraction, so it is development evidence, not an independent architecture benchmark. The separate 30-topic gold set still needs a real five-arm run with retained failures and provisional-scoring caveats.
- This handoff does not assert AWS readiness, a successful public draft, or superiority to PersonaRAG or LightRAG.
