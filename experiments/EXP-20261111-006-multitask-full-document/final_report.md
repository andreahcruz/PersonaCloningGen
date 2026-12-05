# EXP-20261111-006 â€” stopped before training

**Pretraining acceptance FAILED. No adapter was created; zero optimizer steps, zero trained examples and zero supervised training tokens.**

This registered experiment implements and CPU-tests source reconciliation and a candidate multitask preparation. The candidate is rejected, not a final eligible training dataset. The requested GPU run and evaluation remain unexecuted. No model loading, generation, judging, package change, deployment, commit, or prior-artifact overwrite occurred.

## Why execution stopped

1. **Authorship exclusion failure.** Candidate `blog: 17`, cleaned source line 17, explicitly introduces a collaboration with Harry Stebbings, Jason Lemkin and Rory O'Driscoll. It passed the initial guest/transcript screen. The follow-up review records 22 indicator matches across the candidate corpus; these are review flags, not 22 proven third-party authorship findings. The explicit collaboration example alone prevents approval of the source-authorship gate. Generic blog byline uncertainty remains a separately disclosed limitation.
2. **Derived-task preparation defect and severe exposure imbalance.** The initial builder recognized only sentence-final double-newline paragraph boundaries. These cleaned blogs predominantly use single newlines. It therefore produced only 7 openings and 7 continuations. A 250-step plan would visit each opening 114â€“115 times and each continuation 85â€“86 times, with one source document appearing 203 times across tasks. This is a builder limitation, not evidence that the corpus has only 7 valid sentence boundaries. The original mixture has not been changed or trained.
3. **Training startup RAM failed.** Read-only preflight measured 9.776 GiB available against the established 16 GiB threshold. Device usage was 1937 MiB of 16303 MiB; disk free 12.274 GiB; commit 34.103 GiB of 75.158 GiB. The first sandboxed monitor call could not access a Windows performance counter; the approved outside-sandbox call succeeded. Its initial paging value is null by design and does not verify a sustained monitor. Inference thresholds were not substituted for training thresholds.

See `metrics/gates.json` for all 11 gates. Actual accumulation-loss normalization, recovery-storage budgeting, continuous resource monitoring, training checkpoint configuration and GPU checks remain unverified. A frozen validation subset and execution-ready evaluation protocol were not created after failure. Candidate validation chat lengths top out at 1552 tokens, so coverage of genuinely long documents must be addressed without changing split ownership.

## Reconciled ownership â€” rejected candidate, not training clearance

The 24,235 length denominator is reproduced exactly: 3,466 blogs,809 LinkedIn posts and 19,960 X posts. The original EXP-20261001-008 source-family ownership is authoritative; retained relabel assignments agree with it. Missing/conflicting ownership is excluded rather than assigned a new split. Transcripts are outside the written-source pool and none enter this candidate.

| Original split | Candidate documents | Families | Blog | LinkedIn | X | Body tokens | Prepared-chat tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 9,161 | 8,589 | 780 | 367 | 8,014 | 1,229,284 | 1,734,610 |
| validation | 1,467 | 1,459 | 295 | 80 | 1,092 | 229,963 | 313,122 |
| test | 1,435 | 1,428 | 308 | 73 | 1,054 | 236,240 | 317,773 |

The candidate contains 12,063 documents; 12,172 length-eligible documents were excluded. These are exhaustive, disjoint dispositions. Actual approved final train/validation/test counts are **unavailable**, because the candidate failed acceptance. Do not cite 9,161 as an approved training count.

Primary exclusion reasons (one reason per document; all recorded reasons remain in JSONL):

- guest_third_party_or_transcript_marker: 1,344.
- gold_contaminated_family: 39.
- mixed_speaker_or_timestamp_marker: 1,486.
- title_duplicates_supervised_span: 29.
- previously_quarantined_family: 50.
- missing_or_conflicting_historical_ownership: 5,982.
- possibly_incomplete_source: 2,239.
- linkedin_authorship_not_established: 47.
- quoted_or_reposted_material: 1.
- excluded_family_sibling: 236.
- cross_split_or_unknown_duplicate: 719.

All 48 identified non-Jason LinkedIn posts are excluded; 47 have authorship as their primary exclusion and the remaining record has an earlier primary reason. Raw sources and historical assignments are unchanged. Every length-eligible record has an ownership ledger entry. Every candidate and derived row retains source file, physical line, body hash, family ID and original split. Derived targets also record exact character spans.

The duplicate screen compares each candidate against all 29,749 cleaned written records, including rejected and unassigned records. Normalized exact equality and binary hashed word-trigram cosine>=0.80 reject cross-split or unknown-owner matches; 719 candidates were removed directly. Excluded families also quarantine admitted siblings. Same-split duplication can remain and is disclosed by document/family count differences. This operational lexical screen does not prove semantic independence.

Complete targets preserve existing cleaned records byte-for-byte; they do not reconstruct raw scraped page layout. Canonical chat formatting strips surrounding whitespace only; no internal target text is cut. Historical complete-post and partial-task wording is reused. Untitled social prompts use the historical generic topic fallback, avoiding the old target-prefix topic leak. This is an explicit preparation choice, not an instruction-only November variant.

## Proposed exposure, never executed

The example mixture remains 40% complete articles,25% complete short posts,20% openings,15% continuations. Within short posts LinkedIn/X remains 30/70. At 250 steps Ã—16 examples, this means 1,600/1,000/800/600 visits. Source visits are 3,000 blog,300 LinkedIn and 700 X.

| Pool | Available rows | Planned visits | Expected supervised tokens | Token share | Linear compute proxy share | Attention compute proxy share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| complete_article | 780 | 1,600 | 1,637,989.7 | 69.75% | 66.55% | 78.70% |
| opening | 7 | 800 | 222,971.4 | 9.49% | 10.81% | 7.50% |
| continuation | 7 | 600 | 384,000.0 | 16.35% | 16.66% | 12.42% |
| linkedin | 367 | 300 | 72,918.0 | 3.10% | 3.39% | 1.12% |
| x | 8,014 | 700 | 30,634.6 | 1.30% | 2.58% | 0.25% |

Expected unique family coverage is 1704.97, assuming independent within-pool shuffles. The seed 298 dry plan covers 1,780  documents and 1,711 families. Seven blog documents recur across all three article-derived tasks; the maximum document exposure is 203. Each pool completes a pass before repeating a row. This satisfies within-pool ordering but does not make the extreme source exposure acceptable.

Full articles alone contribute 69.75% of expected target tokens; all blog tasks contribute 95.59%, despite 75% of example visits. These global token shares are exposure summaries, not verified gradient weights. Per-example loss averaging would follow example shares; per-accumulation-window token normalization depends on each window's token count. The actual trainer path was not exercised. Installed loss-source behavior alone is insufficient proof of correct accumulation normalization.

Linear chat-token totals and squared-length attention totals are **compute proxies**, not measured GPU time, memory or speed. Length-aware execution batching is not implemented in the rejected plan. Microbatch 1 already has no inter-example padding; any future length reordering must preserve selected identities, probabilities and no-repeat-before-pass ordering.

## Tests and retained evidence

11 focused CPU tests pass, including original input hashes, exhaustive disposition accounting, unchanged ownership and disjoint family splits, complete/derived source-span equality, exclusion of all 48 non-Jason posts, deterministic sampling, no premature within-pool repeats, all 9,175 task-row canonical checks, and the installed preparation/response-masking/collator on 12 length/task representatives. Corrupting EOT labels and forcing undersized capacity are rejected. Tests also reproduce the boundary limitation and confirm that the candidate is refused. Passing those tests does **not** make the failed authorship gate pass.

The input integrity check covers 8 source/split/exclusion/gold files. No claim of a before/after hash audit of every historical model or experiment is made. Original artifacts were only read. `config/pins.json` preserves the prior model/tokenizer identities; local tokenizer hashes were verified, while model weights were not loaded or rehashed in this CPU-only preflight.

The initial registration script encountered a Windows path-key mismatch before writing its manifest; that bookkeeping issue was corrected. It did not change dataset artifacts or trigger model execution. The first resource-counter failure and the successful outside-sandbox check are separately recorded.

## Unavailable requested results

Training curves, validation-loss trajectory, gradient norms, recomputation, VRAM peaks during training, tokens/sec, checkpoint integrity, generation completion/cap behavior, writing quality, persona diagnostics and matched base/relabel comparisons are **not measured** in this experiment. No values are invented or imported from historical experiments. No live judge calibration was attempted. The restored October metric definitions remain unchanged.

`config/proposed_model.json` records the requested stack and stop/checkpoint policy; `config/proposed_evaluation.json` records the unchanged October evaluation requirements. They are reference specifications, not an executable or approved run freeze. `config/evidence_freeze.json` hashes the rejected candidate and evidence for preservation only.

## Recommendation

**Stop; repair preparation before training.** The smallest correction is to recognize sentence-final single-newline boundaries and strengthen explicit collaboration/third-party attribution exclusions, then rebuild in a fresh experiment and re-audit exposure with the same provisional weights. Do not reduce article weight merely to compensate for this defective derived pool. Resolve long-validation coverage using existing owners, verify actual loss normalization, budget three recovery checkpoints plus a separate best checkpoint, and qualify the monitor with at least 16 GiB startup RAM before any later training launch. No automatic resume or additional run was started.

## Final verification

Manifest check: PASS, zero errors/warnings. Project check: PASS, zero errors and the two pre-existing unregistered-experiment warnings. See `raw/manifest_check.json`, `raw/project_check.json`, and `raw/cpu_tests.log`. FT-MTASK-01 remains blocked; preparation testing is complete, while the requested training and evaluation are unexecuted.
