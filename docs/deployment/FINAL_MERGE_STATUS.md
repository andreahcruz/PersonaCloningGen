# Unified candidate status — 2026-12-05 UTC

The separate candidate `i-02466ceab660f8dc9` is **running** in the selected
Region `us-east-2` at `http://3.142.196.172/`. The public Caddy entry point
requires the existing HTTP sign-in. The older demo and rollback instance were
not changed. Andrea requested that this candidate remain running for the final
presentation; do not stop it after verification.

## Integrated release

- This is the uncommitted `codex/final-unified-merge` worktree at
  `/private/tmp/298p-final-unified-merge`, based on `b207591ec6586b2da16ee7fd733ac6967906a033`.
  Candidate source is staged at `/home/ubuntu/298P-final-candidate-20261204`.
  Do not describe the worktree as pushed or immutable until it is committed.
- The unified Generator has Base Llama, PersonaRAG, direct QLoRA,
  LightRAG + Relabel, and Ontology RAG. Step 735 is a separate optional Lemkin
  choice for X/LinkedIn. The Elon interview is reached by selecting Elon on
  `/generate`; it offers RAG, base, and SFT modes. DPO pass 2 remains
  **unavailable** because its separate service is not installed/configured.
- Ontology release `ontology-auto-fa1534c8ebef3640` has 162 eligible claims:
  one historical human-approved and 161 automatically checked. It binds to the
  separate 21,193-row `lemkin_train_only_v2_shadow` Chroma collection. This is
  not a full-corpus ontology. The prior local development coverage check found
  eligible evidence for 14/24 questions; that is not a draft-success score.
- The private llama.cpp server hosts two request-selected LoRAs on one 8B base:
  step 735 (ID 0) and Elon SFT (ID 1). It sleeps after ten idle seconds to
  release RAM and wakes on a new request. Ollama keeps one resident model at a
  time. LightRAG's private retriever has a 6 GiB cap. These controls allow
  sequential CPU requests but introduce reload delays; avoid simultaneous
  generation demos.

## Checks completed on this candidate

- Local backend suite: 254 passed, 15 skipped. Web tests: 27 passed; production
  build passed before and after the homepage copy correction. Candidate images
  built successfully; backend and adapter services are healthy.
- `/healthz`, `/health/dependencies`, `/health/ontology`, `/api/persona`,
  `/api/ontology/status`, `/api/evaluation`, `/api/ask/options`, and the
  step-735 status relay returned 200. The homepage, Generator, and Evaluation
  pages returned 200 internally. Public HTTP returned 401 without credentials,
  as intended.
- Ontology unsupported topic: `insufficient_evidence`, no draft, no writer
  call. Supported churn-reactivation X topic: `complete`, two traceable claims,
  two source cards, writer finish `stop`, evidence screen `supported`.
- Through `/api/generate`, Base Llama, PersonaRAG, direct QLoRA, LightRAG,
  and Ontology each returned a draft. PersonaRAG returned source cards and
  LightRAG returned four source cards. Step 735 returned a complete X draft
  after waking from sleep. Through `/api/ask`, Elon SFT returned a
  `trained_model` answer after waking from sleep.
- LightRAG's memory failure was reproduced and fixed in this candidate:
  first Ollama was OOM-killed, then the retriever hit its old 4 GiB cap. The
  final LightRAG request completed through the ten-minute Next.js relay.
  A diagnostic Node `fetch` client alone timed out after five minutes;
  the deployed relay uses `node:http` with an explicit ten-minute timeout.

## Presentation and research limitations

- These are technical smoke checks, **not** a complete writing-quality
  evaluation. Base Llama and PersonaRAG produced rough X formatting in the
  recorded smoke. Step-735 exploratory outputs included a prior cut-off draft;
  the API now withholds `finish_reason=length` instead of showing it as complete.
- The unchanged 30-topic gold comparison across all methods has not been run
  for this unified candidate. Do not claim one method is superior from these
  smokes or from ontology's 14/24 retrievable-evidence count.
- Elon SFT shows related real passages, but only Elon RAG puts passages in the
  writing prompt. The homepage now states that distinction.
- The candidate is a CPU-only research demo. First requests after idle sleep
  or an Ollama model switch can be slow. Keep it running for the presentation;
  its EC2 compute and attached storage continue to incur project charges.

## Recheck before the presentation

1. Open `http://3.142.196.172/` and sign in with the existing site credentials.
2. On `/generate`, use the churned-customer reactivation topic for the narrow
   supported Ontology demo. An unrelated topic should report insufficient
   evidence, not invent a draft.
3. Select Elon on the Generator page for the interview. Choose SFT for the
   trained-model comparison and allow time for the sleeping adapter to wake.
4. Run methods one at a time. If LightRAG fails, inspect the private retriever
   and Ollama logs; do not silently substitute another method.
