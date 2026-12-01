# Ontology RAG experimental release — local status (2026-12-01)

This is a **local research prototype**, not an AWS deployment or a validated
five-method performance result. It implements Kevin's passage-first design:
query the unchanged Chroma v2 index, map retrieved rows to admitted sources,
expand to eligible `author_claim.v1` assertions, and pass short claims to the
existing Relabel writer. The LightRAG store, Chroma vectors, embeddings, and
existing four generation methods have not been changed.

## Implemented and tested

- Release `ontology-auto-3026827b2c37b024` is at
  `artifacts/ontology-contract-auto-v3-20261201`. Its JSON and DuckDB archives
  agree and its checksums verify. It keeps the previous human-reviewed release
  intact and uses a separate `human_reviewed_v1_plus_automatic_checked_v2`
  policy. Automatic checks do not create fake human approvals.
- The 24 admitted sources produced 69 recorded extraction candidates in the
  bounded development run. Four pass the current automatic release gate; one
  earlier assertion is human-approved. The other 65 require review or fail
  checks and are **not** retrievable. The four human-rejected V7 calibration
  cases are explicit vetoes. This is not independent evidence that the
  automatic validator is accurate on unseen sources.
- Chroma v2 identity is verified: `lemkin_train_only_v2_shadow`, 21,193 rows,
  768 dimensions, with the pinned `nomic-embed-text` digest. The release binds
  nine admitted row IDs to frozen source versions. It neither changes the
  index nor creates claim embeddings. Exact passage support is distinguished
  from document-level expansion; only passage-supported eligible assertions
  reach Relabel.
- Missing/mismatched release artifacts, Chroma row bindings, model digests,
  stale evidence, rejected assertions, and conflicts fail closed. A request
  with insufficient evidence returns no draft and records `writer_called=false`.
  Automatically checked claims are labeled separately in the API and UI.
- The local FastAPI and built Next.js relay were exercised together. The
  website relay returned ontology `ready`; an unsupported LinkedIn request
  returned `insufficient_evidence`, an empty draft, and an audit confirming
  zero writer calls. A supported X request reached Chroma v2 and Relabel.
- Backend tests: 197 passed, 4 skipped. Frontend tests: 23 passed. The
  production Next.js build and `git diff --check` passed.

## Important failures and limitations

- Development coverage is narrow: on Kevin's 24 questions, only **3/24** had
  any eligible evidence and **0/24** met the current three-claim blog floor.
  All 24 blog requests would refuse; there were no retrieval errors. See
  `artifacts/ontology-contract-auto-v3-development-coverage-20261201.json`.
- The local supported X draft passed observable format checks but added two
  claims not justified by its sole source assertion. The source-backed claim
  was only that Lemkin discourages *raising prices as a growth strategy*; the
  draft also said this means the founder has run out of ideas and that price
  increases will backfire. Those additions are **not established by this
  evidence**. Treat this as a failed faithfulness sample, even though the API
  returned `status=complete`. Deterministic punctuation/length/number checks
  do not establish factual or semantic faithfulness. A separately recorded
  generic one-claim X prompt tightening (`EXP-20261201-002`) still invented
  unsupported explanations, so that prompt was reverted rather than promoted.
- The unchanged 30-topic gold questions have been prepared for evaluation,
  but reference answers/support have not been adjudicated and no valid
  five-method correctness/faithfulness comparison has run. The local checkout
  also lacks the legacy PersonaRAG and separate LightRAG runtime data needed
  to execute all methods together. Missing results and cost data must remain
  unavailable, not be invented.
- Five eligible claims are a narrow ontology layer over a 21,193-row passage
  index, **not** a verified ontology for all indexed material. The current
  schema intentionally excludes many observational statements rather than
  misclassifying them as recommendations. The already-recorded targeted-advice
  audit (`EXP-20261129-027`) examined 38 further candidates and found no
  novel automatic passes after duplicate and current-policy checks; it does
  not provide a safe shortcut to broader coverage.

### Bounded metric/role follow-up

The original extractor's recorded candidates were all advice predicates, so
`tools/ontology_typed_extraction.py` tried a separate, candidate-only metric
pass on admitted pilot articles. The first run (`EXP-20261201-003`) exposed a
blank-period validation gap: a Salesforce percentage with no measurement
period was incorrectly marked an automatic pass candidate. The corrected
two-source run (`EXP-20261201-004`) withheld all four candidates. A narrower
time-bound run (`EXP-20261201-005`) produced two model/verifier passes, but
inspection found that one attached an annual period to UiPath ARR while the
sentence used it for growth, and the other omitted Zoom's 13-quarter duration.
The deterministic, zero-model-call rescreen (`EXP-20261201-006`) flagged both
as needing review. **None were published, and the eligible count remains five.**
This is a concrete false-pass finding, not evidence that automated semantic
validation is calibrated on fresh metric claims. The recorded model outputs
and corrections are preserved for a future metric-binding regression set.

The deadline-sized follow-up (`EXP-20261201-007`) scanned **all 24 admitted
articles** for explicit time-bound numeric lines. Only three articles matched
that intentionally narrow pattern; the local extractor produced five more
candidates, and all five remained review-required. It did not extract every
possible role, recommendation, or observation from those articles, so this
screen is not a claim of exhaustive coverage. The earlier full-source advice
run had already extracted 69 candidates across the 24 articles, with four
automatically eligible under the release policy. Together these runs show the
current bottleneck is safe claim extraction/validation, not missing Chroma
embeddings. No new claims were added to the candidate release.

## Reproduction and release boundary

Run these in the active `codex/ontology-rag-candidate` checkout with the
isolated Python environment and local Ollama/verified copy of Chroma v2:

```sh
/private/tmp/298p-ontology-rag-test-venv/bin/python -m pytest -q
npm --prefix web test
npm --prefix web run build
/private/tmp/298p-ontology-rag-test-venv/bin/python -m tools.verify_ontology_release --release artifacts/ontology-contract-auto-v3-20261201 --package /Users/andreah/Downloads/chroma-v2-snapshot-20261005
/private/tmp/298p-ontology-rag-test-venv/bin/python -m tools.smoke_contract_ontology_local --release artifacts/ontology-contract-auto-v3-20261201 --out /private/tmp/ontology-smoke-recheck-20261201 --chroma-port 8100 --skip-writer
```

The source snapshot in Downloads must remain untouched; serve a byte-verified
working copy for the smoke test. The release builder is
`tools/build_contract_ontology_release.py`; it refuses to overwrite an
existing release and checks recorded screening counts, Andrea's V7 vetoes,
source hashes, Chroma identities, and JSON/DuckDB parity.

**AWS remains unchanged.** Do not promote this as an evidence-faithful fifth
method or report a five-method accuracy result yet. The next gate is to improve
claim coverage without loosening the four-predicate contract, make supported
drafts pass human evidence-faithfulness inspection (or fail closed), then run
the frozen comparison and stage a separate AWS candidate. Keep the existing
demo and rollback instance intact throughout.
