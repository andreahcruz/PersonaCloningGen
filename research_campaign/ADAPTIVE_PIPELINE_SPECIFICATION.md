# Adaptive pipeline specification

This is the routing specification after EXP-20261201-002. It does not turn every component on for every request. Fine-tuning only remains implemented, available, and the operational fallback.

## Inputs

The router sees the medium, the writing task, whether the user supplied information, whether the request asks for documented author perspective, whether it asks for factual grounding, and the prompt and output budgets. The reliable total remains 4,096 tokens. New tokens are the smaller of the medium ceiling and the room left in that total.

## Defaults that the experiments support

Ordinary blog, X, and LinkedIn requests use one user turn and no system message. The blog line is the historical instruction. X and LinkedIn use the topic-conditioned instruction. Temperature 0.7, top-p 0.9, and repetition penalty 1.15 stay. The closeout tokenization path stays. Pass 2 stays.

A 256-token X stop on the length ceiling is recorded as truncation. It is not reported as a finished X post. The same rule applies when a LinkedIn draft hits 768 tokens.

## Routing that is implemented and provisional

User-supplied information is a required slot. It is placed in the system message, the medium instruction stays in the user message, and the assembler is not allowed to drop that slot. After generation, the required strings are checked. If they are absent, the run is a context miss. The system must not describe that draft as having used the supplied information. There is no automatic rewrite. The controlled test showed that placing the facts correctly is not enough for this adapter to use them, in either the system message or the user message.

Factual grounding, when the request asks for it and the user did not supply the facts, uses the compact slots: two 40-word dense excerpts, up to four LightRAG lines, one 35-word same-medium style example, and one empirical length line. Persona text is added only when a stored framing phrase overlaps the title. This pack fit in 351 to 415 tokens on the titles that were tried, with retrieval included. It is provisional. It did not beat fine-tuning alone on blogs by a margin that would change the default, and the confirmation LinkedIn pack hit the ceiling on both fresh titles.

Perspective-only requests do not add the global persona summary. The earlier global summary hurt. The overlap-only line is the implemented substitute, and on this panel it was usually omitted because the titles did not overlap.

X length guidance is an implemented prompt variant. It is not the default. It stopped the three old-panel posts and none of the two fresh posts.

## What stays available for the later comparison

The standalone fine-tune, the historical social placeholders, dense retrieval, LightRAG, the persona profile, and the empirical format line all remain callable. The YAML heading template is not the medium contract. No request is required to call all of them.

## Not claimed

Grammar, paragraph order, and claim consistency are still unmeasured. Style distance and topic coverage are proxies. The qualitative readings in the audit are judgments. None of those are a validated semantic score, and the Qwen judge is not part of this router.
