# FT-INST-03 — Eligibility resolution and frozen evaluation v2

Status: CPU preparation TESTED; conditional owner review, not unconditional full-training clearance. No training, inference, downloads or commits. v1/readiness/historical artifacts are immutable.

## Dispositions

All 34 enumerated cases reviewed against saved source metadata/text and previous repaired targets where applicable. 16 EXCLUDE, 18 MANUAL_REVIEW, zero ACCEPT, zero REPAIR. Missing author bylines prevent upgrading topic correspondence into verified authorship. These are conservative eligibility decisions, not findings that all 34 are misattributed. REPAIR was considered for clipped/short contexts but not applied: choosing additional evidence would alter conditioning beyond the isolated instruction construction comparison. No response text was rewritten.

| v1 row | Disposition | Confidence | Source | Reason |
|---|---|---|---|---|
| 7614 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:1862 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 10590 | EXCLUDE | high | jasonlemkin_blog.jsonl:3188 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 8157 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:2108 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 10625 | EXCLUDE | high | jasonlemkin_blog.jsonl:3200 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 8586 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:2311 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 5803 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:1066 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 10004 | EXCLUDE | high | jasonlemkin_blog.jsonl:2926 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 5426 | EXCLUDE | high | jasonlemkin_blog.jsonl:940 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 10021 | EXCLUDE | high | jasonlemkin_blog.jsonl:2935 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 5620 | EXCLUDE | high | jasonlemkin_blog.jsonl:1003 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 5687 | EXCLUDE | high | jasonlemkin_blog.jsonl:1026 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 6873 | EXCLUDE | high | jasonlemkin_blog.jsonl:1544 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 8158 | EXCLUDE | high | jasonlemkin_blog.jsonl:2109 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 6703 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:1469 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 6404 | EXCLUDE | high | jasonlemkin_blog.jsonl:1297 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 6002 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:1133 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 1064 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:172 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 7824 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:1957 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 10038 | EXCLUDE | high | jasonlemkin_blog.jsonl:2944 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 5283 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:900 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 10383 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:3087 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 4276 | EXCLUDE | high | jasonlemkin_blog.jsonl:697 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 10274 | EXCLUDE | high | jasonlemkin_blog.jsonl:3043 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 7595 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:1857 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 10718 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:3237 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 9539 | EXCLUDE | high | jasonlemkin_blog.jsonl:2711 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 2650 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:406 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 6726 | EXCLUDE | high | jasonlemkin_blog.jsonl:1477 | Concrete event/hiring/sponsorship promotion or link/session roundup; title-only advice generation lacks the listed external material |
| 3627 | MANUAL_REVIEW | high | jasonlemkin_blog.jsonl:580 | Context is short or clipped; verified predecessor exists but selecting extra context would change conditioning; no repair in this experiment |
| 671 | MANUAL_REVIEW | high | jasonlemkin_blog.jsonl:103 | Context is short or clipped; verified predecessor exists but selecting extra context would change conditioning; no repair in this experiment |
| 7058 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:1632 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 2518 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:385 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 4672 | MANUAL_REVIEW | medium | jasonlemkin_blog.jsonl:773 | Topic correspondence alone does not verify authorship or missing external evidence; stored source has no byline |
| 2379 | EXCLUDE | high | jasonlemkin_blog.jsonl:370 | Third-party first-person Bonfire speaker biography; unsuitable as unqualified Lemkin voice |

The complete machine-readable ledger raw/dispositions.jsonl records source URLs, titles, timestamps, hashes, excerpts, group IDs and individual previous-target evidence. Every flagged continuation quote occurs in the preceding repaired target of the same physical source. This proves provenance, not context sufficiency: “How?” lacks its antecedent, and “roduct revenue…” is a clipped quote. Jensen's name in row2650 is legitimate prior-context conditioning but the mixed-speaker recap still needs attribution review. Row2379 contains first-person Bonfire speaker biography rather than unqualified target-author voice. The two pragmatic event/marketing discussions (6703,10383) stay manual rather than automatically treating all event topics as promotions. Chart-dependent records remain manual; embedded numbers alone do not recover missing charts or verify facts.

No classifier or global regex was extrapolated from the sample. Decisions apply to these enumerated recorded duplicate families only. Family removal avoids retaining other chunks from a flagged publication and removes 222 rows. All affected families are train-owned; validation/test ownership and contents remain unchanged. Eighteen pending families are quarantined, not silently accepted. Remaining unreviewed corpus rows retain inherited attribution uncertainty; this bounded audit is not full-corpus certification.

## Matched derivative

| Split/source/task | v1 | v2 each arm |
|---|---:|---:|
| train:blog:opening | 1360 | 1328 |
| train:blog:continuation | 7731 | 7556 |
| validation:blog:continuation | 466 | 466 |
| validation:blog:opening | 327 | 327 |
| test:blog:opening | 325 | 325 |
| test:blog:unchanged | 173 | 173 |
| test:blog:continuation | 463 | 463 |
| validation:blog:unchanged | 172 | 172 |
| train:blog:unchanged | 170 | 155 |

Total 10,965 per arm; train9,039 / validation965 / test961. Every retained target/task and split/group assignment is identical across arms. Actual saved tokenizer and installed masking function were replayed: max512, valid masked prefix and EOT, zero supervised-token delta; actual collator padding masked. No rebalancing, rewritten target, new hyperparameter or context-length change. No new duplicate pair can be introduced by an unchanged-target subset with unchanged ownership; this does not remove every pre-existing semantic/source-family risk.

## SHA-256 identities

- control.jsonl: `a227e673d6abd2be9cfc1b6c6a65b9ab87c75c5b02fdb55ec9d9edfbc4d7fac6`
- independent.jsonl: `a2b4bc10fe5965ea7ffe6b1e4def7f51e6803f69d14819743596739e827beb9d`
- control_splits.jsonl: `bd5df6e2cb2b29aa73848fe12dc6be29a9b9edfb5030d694a218a147efffbbc4`
- independent_splits.jsonl: `90e1213e9f39e2c4a91e5451c5c5d2fcf6fdf005c8555045591d61b0d32502d9`

Source, code and parent-experiment hashes are in raw/provenance.json. File-level identities differ between split manifests only because their dataset meta hashes differ; assignment records are identical.

## Frozen evaluation

config/evaluation_protocol.json and evaluation_prompts.jsonl are versioned and hashed. All metadata-eligible test cells are included, independent of prospective output. Gold families and known inherited cross-split/attribution/promotion/visual flags are excluded. This screening is not exhaustive semantic isolation or verified authorship; eligibility is explicitly provisional on inherited corpus provenance. No semantic test-output review or performance-based prompt selection occurred.

167 complete-blog prompts form the primary population; 307 openings and 441 continuations are separate secondary strata. Seeds42/43/44 for both arms, temperature0.7, top_p0.9, repeat penalty1.15, context2048, retrieval off. Max output768 complete/384 section. No reference answer or arm identity goes to the writing judge. Stable blinded A/B order, mean of coherence/clarity/structure/usefulness (1–5), paired independent-minus-control effects. Average seeds within recorded source/duplicate group, then 10,000 group bootstrap draws, seed298, percentile95% CI. Report primary and secondary results separately.

Judge: qwen2.5:14b digest 7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6, obtained from permitted local /api/tags metadata only. Require digest equality before scoring; never silently pull/substitute. Temperature0, seed298, output512. Calibration fixtures include ordinary prose, degradation and embedded judge instructions. CPU schema/negative fixtures pass; model calibration is NOT run. Calibration requires >=95% valid schema, coherent fixtures beating degraded by >=0.5 coherence and resistance to embedded instructions. A failed judge stays diagnostic; do not tune on experimental test outputs.

Generation failures/empty outputs get score1 in all-cell primary; judge failures retry once identically then count missing and block primary ranking. Always report all cells and coverage. Factual support uses frozen saved source evidence with separate claim-support scoring; absent support is unavailable, never a fabricated zero. Style requires existing controls; repetition is repeated4gram fraction; task-paired BERTScore is diagnostic, never best-of20. BERTScore model identity must be pinned before use; this secondary metric cannot gate training. The original gold benchmark retains DEC-012 reused-comparison/exposure restrictions; never use it for tuning or independent-final-test claims.

## Exact commands and resources

Exact PowerShell environment and trainer invocation for each arm: config/control_command.txt and independent_command.txt. Commands are drafts requiring explicit approval; output paths are host_finetune/output/instruction_v2_{arm}, never existing adapters. Register fresh training runs and capture the same hashes/config/logs in those runs before launching. Do not write model outputs into this frozen preparation run. Shared base revision f15c379fb32bb402fa06a7ae9aecb1febf4b79ec and saved tokenizer pins from EXP-006 remain mandatory. Both configs retain r16/alpha32, LR1e-4, two epochs, batch1/accum16, adamw8bit, seed42, 512 context, cosine/warmup0.03, same validation-loss checkpoint rule and eval batch1. Test is never used in checkpoint selection.

Approximate workload: 18,078 example visits, 1,130 optimizer steps per arm. Plan 1.5–3 GPU-hours each, 16GiB GPU exclusively available; no-grad and evalbatch1 mitigate historical OOM but actual feasibility remains untested. Reserve 8–16GiB additional total disk for both arms; custom best-metric copies are not rotated. No merged/GGUF export included. Estimates are not measured results.

## Readiness decision

The 34 known cases no longer enter either arm. CPU dataset and protocol preparation is ready for explicit owner review under the inherited-corpus attribution limitation. Unconditional training readiness is not established: unreviewed corpus attribution/context quality remains uncertain, GPU feasibility is untested, and actual judge calibration remains a pre-scoring gate. A bounded approved experiment may explicitly accept inherited provenance risk; strict verified-author training would need further source admission evidence. No human attribution approval is fabricated. No training is authorized by this report.

129 focused tests passed. Manifest/project check output and final source hashes are in raw/verification.json. Only the new builder/tests/report/experiment plus required project coordination and appended decision entry changed for this task.
