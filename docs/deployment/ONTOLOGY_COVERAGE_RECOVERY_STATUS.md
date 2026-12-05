# Ontology coverage recovery checkpoint

Local experimental work only. The live AWS release and the original Chroma v2
package have not been changed. The unchanged index is
`lemkin_train_only_v2_shadow` (21,193 passages, `nomic-embed-text`, 768 dimensions).

## Completed

- Selected 105 additional train-only blog articles using Kevin's 24 development
  questions plus a fixed-seed diversity sample. Gold answers and scores were
  not used for selection. These are admitted for candidate extraction, not
  human-authorship-verified and not claim-approved.
- Replayed the first 17 previously admitted articles from their recorded model
  responses with zero new model calls; extracted the remaining seven. Together
  with a five-article new-source batch, the completed runs record 82 candidates
  and nine preliminary automatic passes. The other candidates remain withheld.
- Built local expanded release `ontology-auto-051c87c0055af610` at
  `artifacts/ontology-coverage-v4-20261204-new105`: one historical
  human-approved and 23 automatically checked claims from 24 previously
  admitted and 105 newly selected articles. JSON/DuckDB parity, release
  checksums, and the source Chroma v2 package verify. The two 50-article runs
  yielded 476 candidates and 26 preliminary automatic passes between them;
  later support-binding and publication gates withheld additional claims.
  This release is local and has not been deployed.
- Retrieval-only development check: seven of 24 questions returned a claim,
  with no retrieval errors. Some matches are off-topic or only partially
  responsive, so **7/24 is not answer coverage**. The result is in
  `/private/tmp/ontology-new105-development-coverage.json`. A distance-only
  diagnostic found 14/24 at threshold 0.36 and 23/24 at 0.40, but inspection
  showed many unrelated claims; raising the threshold would inflate apparent
  coverage without establishing answer relevance. The 0.30 release gate stays.
- Real local FastAPI run across all 24 development questions: **one complete,
  17 insufficient-evidence refusals, six drafts withheld, zero transport
  errors**. All cells were retained at `/private/tmp/ontology-new105-dev-api-run/raw/`.
  Its original summary omitted the six withheld drafts; the per-question
  records are intact and the runner has been corrected for future runs.
- Real local smoke for the customer win-back topic: X, LinkedIn, and blog
  returned short drafts containing only eligible claim text; the YouTube
  script added unsupported details and was withheld. Unrelated requests
  refused in all four formats with no writer call. The draft screen now has a
  narrowly scoped exact-claim path after its LLM verifier falsely rejected a
  verbatim eligible claim. This is still an automated screen, not a semantic
  truth guarantee.
- The built Next.js `/api/ontology/status` and `/api/generate` relays passed a
  local browser-path smoke test against the new release. Readiness means
  artifacts and dependencies are valid, not that broad answer coverage exists.
- The frozen 30-topic gold set was checked **once for retrieval availability**
  after freezing this evidence release, using only question IDs, formats, and
  topics. Two of 30 topics retrieved a claim, but inspection found both claims
  off-topic (access controls for an AI-adoption question; unicorn status for a
  Cloudflare-numbers question). Thus this is **not two supported answers** and
  no held-out answer-quality score is claimed. The result is
  `/private/tmp/ontology-new105-gold-retrieval.json`. Gold references were not
  used in prompts, source selection, or tuning, and this release must not be
  modified in response to the result.
- Removed the artificial two-/three-claim floor for longer ontology formats.
  One eligible claim can now produce a shorter, scoped answer. The other four
  methods' prompts and model settings remain unchanged.
- Connected the ontology draft screen to the API. Unsupported, incomplete,
  off-topic, or uncertain drafts are withheld from the UI while raw output is
  retained in the private audit. The screen is automated, not proof of truth.
- Backend suite: 219 passed, 15 skipped. Frontend: 24 tests passed and
  production build passed.

## Running and pending

- All 105 selected additional articles have now been processed in recorded
  runs; the release is verified. A controlled all-five-method *generation*
  comparison and AWS candidate deployment remain pending. The held-out gold
  retrieval check above is not a generation or correctness benchmark. This
  checkpoint is **not production-ready** and must not be presented as a
  validated full-corpus ontology or a completed five-method comparison.

## Coverage diagnosis and release decision

- The principal bottleneck is not the number of Chroma passages. Across the
  recorded v10 runs, 558 distinct candidate claims were proposed, but only 35
  passed the preliminary automatic checks and 23 new claims survived support
  binding and publication. The strict four-predicate schema, source-quote
  alignment, advice-versus-observation distinction, and number/condition
  binding are the main filters. Processing additional arbitrary articles with
  the same protocol does not guarantee useful claims for the questions.
- Retrieval similarity alone is also insufficient: several of the seven
  development questions with a retrieved claim matched a different subject.
  Of the seven writer calls, six outputs were withheld for unsupported,
  off-topic, or incomplete content. Loosening the distance gate would make
  this worse, not demonstrate higher answer coverage.
- This local release is suitable as an auditable **experimental** fifth method
  with explicit refusals and visible limitations. It does not meet a
  production-readiness claim, a broad-coverage demonstration, or the proposed
  five-method research comparison. Keep the current AWS demo untouched until
  a separate candidate passes the stated end-to-end and evidence checks.

The two earlier preliminary release directories are marked failed; the third
passed file checksums but failed runtime parity and is also explicitly marked
invalid. `preliminary29-v4`, `question50`, and `new105` passed local runtime
checks; `new105` is the latest local evidence release.

## 2026-12-04 observation-extension checkpoint

- Added a versioned `observes` relationship without changing the four
  historical predicates or their releases. Extraction run
  `EXP-20261204-013-ontology-v11-approved24` processed all 24 admitted
  articles: 199 candidates, 38 preliminary automatic passes, 161 routed to
  review/withholding, and zero transport failures. Every original window hit
  the three-claim cap, so this is not exhaustive extraction.
- Published local v5 release `ontology-auto-8c5f878863a4e0e4` at
  `artifacts/ontology-observes-v5-20261204-approved24`: **53 eligible claims**,
  comprising one historical human approval and 52 separately labeled
  automatically checked claims. JSON/DuckDB parity and the original Chroma v2
  package checksums pass. The prior v4 release remains unchanged.
- With the bounded topic-fit screen, the new release provides eligible evidence
  for **8/24 development questions**. The other 16 remain explicit
  insufficient-evidence cases. This is retrieval coverage, **not 8 completed
  drafts** and not the 18/24 development target. A read-only distance
  diagnostic found more near neighbors at looser thresholds, but many are
  off-topic; the release threshold remains 0.30.
- A live local Next.js relay → FastAPI → Chroma v2 → claim expansion → Relabel
  run produced a supported X draft and an unsupported-topic refusal with no
  writer call. A first supported attempt was withheld after the writer prompt
  used the claim list instead of the original topic. That wiring was fixed;
  the failed run remains recorded. A narrowly scoped exact-claim coreference
  check then corrected a false rejection of “He” referring to an immediately
  preceding exact Jason Lemkin claim. X, LinkedIn, blog, and YouTube now
  complete on the win-back smoke topic, though the outputs are very short and
  nearly identical; prompt-echo warnings remain visible.
- A new recorded v11 extraction batch on 50 previously selected train-only
  articles is running as `EXP-20261204-020-ontology-v11-new50-dev`. It has not
  been incorporated into the immutable v5 release. The full 24-question draft
  evaluation and frozen 30-gold comparison remain pending.

## 2026-12-04 separate AWS candidate verification

- Reused only the separate ontology candidate `i-02466ceab660f8dc9` in the
  selected Region `us-east-2`. The stable demo and rollback instances were not
  started or changed. Staged the v5 release in a new directory, verified its
  checksums and Chroma v2 identity in the candidate backend image, and rebuilt
  the candidate backend/web without changing the legacy Chroma or LightRAG
  stores. The release remains **experimental**, not promoted as production.
- Candidate `/healthz` and `/health/dependencies` returned `ok`;
  `/health/ontology` returned `ready`, 53 eligible claims, 21,193 documents,
  and collection `lemkin_train_only_v2_shadow`. The frontend persona relay
  returned Jason Lemkin. Unauthenticated Caddy access returned HTTP 401.
- The first live ontology request failed closed with HTTP 503 because the
  CPU topic-relevance model exceeded its original 120-second timeout. Raised
  that internal timeout to 240 seconds without changing the 600-second
  request ceiling; focused ontology/API tests passed (28 tests). After a
  candidate-only backend rebuild, the same X request completed with two
  evidence claims and a short 24-word draft. Completion and format checks
  passed; prompt-echo remained a warning. An unrelated cake request returned
  `insufficient_evidence`, no draft, and an audit record with
  `writer_called=false`.
- Through the candidate Next.js `/api/generate` relay, Base Llama completed
  with zero sources, PersonaRAG completed with four, direct QLoRA completed
  with zero, and LightRAG completed with four. The first LightRAG test client
  used Node `fetch` and timed out on response headers after five minutes;
  the backend subsequently returned HTTP 200. A repeat with a long-lived
  client returned HTTP 200 and a draft. This confirms the relay path but also
  exposes substantial CPU latency, especially for LightRAG.
- Stopped only candidate `i-02466ceab660f8dc9` after verification, per the
  requested cost-saving behavior. Its EBS disk, staged release, and prior
  candidate source remain for restart; stopped EBS storage may still incur
  charges. Restart may assign a new public IP. No five-method quality
  comparison, 18/24 supported-draft result, or 30-gold generation benchmark
  has been established by these smoke tests.
- Prepared `artifacts/ontology-gold-comparison-v1-20261204/questions.json`
  from the unchanged 30-topic gold file as a scoring-only input. The local
  checkout's LF bytes hash to
  `bb7c787e98292bafedd158f2c28657d42c702009289447e94dd6e2db4e2a022b`;
  reconstructing the historical CRLF bytes hashes to Kevin's recorded
  `d7c4f997899e28f28eb3ea9aa3417857da6f0666acbf72fd8ac31422034e520e`.
  Gold references have not been used to select extraction sources or tune
  retrieval. The post-timeout full regression suite passed: 241 backend tests
  and 24 frontend tests.

## 2026-12-04 evaluation-preparation checkpoint

- The 50-article v11 extraction run `EXP-20261204-020-ontology-v11-new50-dev`
  completed: 708 candidates, 129 preliminary automatic passes, 579 withheld
  for review, and one prompt-budget failure. The preliminary passes are not
  themselves publishable claims. Nearly every original window hit the
  three-claim cap, so this is not exhaustive extraction.
- Published a separate v6 release at
  `artifacts/ontology-observes-v6-20261204-approved24-new50` with release ID
  `ontology-auto-fa1534c8ebef3640`: 162 eligible claims (one historical
  human approval and 161 automatically checked). The builder checked exact
  passage binding and JSON/DuckDB parity; the independent package verifier
  confirmed release file hashes and Kevin's original Chroma v2 package
  identity: 21,193 rows, 768 dimensions, and the shadow collection. The v5
  release and AWS candidate were not changed.
- The five-method comparison runner now constructs one shared brief for each
  method and excludes gold reference answers and rubric facts from generation
  requests. Its report separates returned drafts from drafts that also pass
  observable format and completion checks. These are not correctness scores.
- Re-ran the complete local regression suite after these changes: 243 Python
  tests passed, 15 skipped; 24 frontend tests passed; the Next.js production
  build succeeded. The real Chroma v2 + Ollama development diagnostic
  `EXP-20261204-021-ontology-v6-development-coverage.json` covered **14/24**
  questions with eligible evidence passing the automatic topic-fit screen (up
  from v5's 8/24), with
  ten explicit insufficient-evidence results and zero retrieval errors. This
  is not 14 completed or factually verified drafts, and it remains below the
  18/24 development target. The 30-topic generation comparison has **not**
  been run on v6.
