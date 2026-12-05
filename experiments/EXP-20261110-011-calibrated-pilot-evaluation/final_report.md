# EXP011 — Partial evaluation and resource stop

**Status: partial; stopped at the revised startup resource gate.** Calibration execution and all48 base fixed-budget responses completed. The pilot adapter was not loaded: its next preflight had 10.43GiB available RAM, below12GiB. No automatic retry or gate reduction was performed.

## Decision

**D — Repair and validate this evaluation implementation before claiming persona improvement or scaling training.** This does not establish that the underlying persona objective is wrong or that instruction-judge.v3 is fundamentally defective. EXP011 has no matched base/pilot pairs and all three new channel gates failed; improvement, regression and equivalence are unestablished. No larger training is recommended from these results.

## Resource-policy change and validation

The user-approved inference-resource.v2 applies provisional12GiB startup RAM separately to one Llama generation model or one pinned Qwen judge. It preserves4GiB runtime RAM,1.5GiB GPU headroom,commit strictly below90%,paging supervision and30minutes/job. Startup disk requires the original4GiB floor plus512MiB reserve:128MiB output/judge artifacts,128MiB telemetry/logs and256MiB temporary cache. Cached local weights only; no downloads or checkpoint saving. This bounded estimate passed and was monitored. It is not a universal resource guarantee.

Nine policy/Windows-worker boundary tests,11 original frozen CPU tests and4 paired-analysis tests passed. All original frozen configuration bytes are preserved. v2 uses new isolated runtime/generation/supervisor files; only the resource/execution policy changes. The original16GiB preflight failure remains untouched. calibration_attempt02 exposed a tested-and-corrected filter false positive: an idle Ollama service and WDDM desktop application listings are not active model workers. Actual Python/model runners and loaded Ollama models remain blocked. No unrelated process was terminated.

- calibration_attempt03: execution PASS, 42.1s; sampled device peak 12.84GiB; minimum available RAM 12.03GiB; maximum commit 53.3%; minimum disk 4.63GiB.
- fixed_M1_v2: execution PASS, 478.3s; sampled device peak 8.11GiB; minimum available RAM 7.03GiB; maximum commit 55.6%; minimum disk 4.58GiB.

Loading produced high instantaneous paging readings. The established degradation rule requires sustained excessive paging with low GPU utilization after the120second warm-up; it did not trigger. No operational RAM/VRAM/commit/disk floor was violated during the completed jobs. Device telemetry is sampled, so transient unsampled peaks remain possible. The successful jobs establish monitored feasibility for those workloads only; the subsequent real12GiB startup failure remains a blocker, not an inference failure.

## Calibration

- style: FAIL; schema-valid 100.0%; 5/6 controls passed.
- quality: FAIL; schema-valid 11.1%; 1/9 controls passed.
- facts: FAIL; schema-valid 100.0%; 4/5 controls passed.

Twenty agent-reviewed functional controls produced28 judge calls:12valid fixtures,8invalid fixtures after two attempts each,8retry calls. All use the pinned Qwen2.5:14B digest. These are not independent human-rating validation.

Quality: all16invalid attempts failed ending-schema validation; the model copied the literal `"..."` placeholder from the prompt example rather than using an allowed ending enum. Style: the length-invariance fixture had a two-point gap, exceeding its frozen tolerance. This single fixture does not prove causal length bias; the extra paragraph could alter perceived rhetorical style. Facts: advice was labeled unverifiable instead of not_applicable. All frozen gates are retained; none were relaxed after seeing outputs.

The60planned paired slots in each of3channels are explicitly `not_scored_calibration_failed` (180missing-score records, not180completed judge evaluations). No full-suite judge calls occurred. These missingness records do not imply generation completion. Raw calibration responses, exact requests and retry histories remain preserved.

## Generation coverage and descriptive base-only results

- Fixed budget: base48/48; pilot0/48.
- Completion-aware subset: base0/12; pilot0/12.
- Total48/120 response cells;72missing.48distinct source families have base outputs;0families have a completed matched pair.
- No completed generations were rerun. No malformed, duplicate, empty or failed completed base cell was found by expected-key/token validation; see metrics/generation_integrity.json.

Base-only: 15,202 new tokens; mean 316.7tokens and247.5words; median183.5words.0/48cap hits;48/48EOS/EOT terminal stops. Generation-only throughput 34.4tokens/s over442.0s, excluding load.28/48meet requested word ranges. Mean repeated4gram fraction0.0017. All48first-eight-word openings are distinct; this is a surface-diversity diagnostic, not semantic diversity.

- author_stylistic: n8; mean191.5words/242.2new tokens; cap0/8; terminal8/8; word-range pass5/8; repeated4gram fraction0.0000.
- blog_opening: n8; mean150.0words/194.6new tokens; cap0/8; terminal8/8; word-range pass6/8; repeated4gram fraction0.0010.
- complete_article: n8; mean587.4words/752.5new tokens; cap0/8; terminal8/8; word-range pass1/8; repeated4gram fraction0.0079.
- linkedin: n8; mean179.4words/224.4new tokens; cap0/8; terminal8/8; word-range pass8/8; repeated4gram fraction0.0000.
- short_social: n8; mean91.8words/118.0new tokens; cap0/8; terminal8/8; word-range pass1/8; repeated4gram fraction0.0000.
- topic_generalization: n8; mean285.2words/368.5new tokens; cap0/8; terminal8/8; word-range pass7/8; repeated4gram fraction0.0012.

Raw generated token IDs, final token, distinct EOS/EOT identity/flags, actual lengths, configured budgets, input fingerprints, seed, memory peaks and stop reason are retained in each atomic cell. EOS/EOT can share an ID, so flags are not counted twice. A terminal token is not proof of a coherent conclusion. Conversely, a cap hit would not prove that more tokens produce a good ending. The completion-aware budget question remains unanswered because that subset did not run.

## Quality, factual support and uncertainty

Author style, coherence/organization, topical relevance and instruction adherence: matched n0; both model scores, paired differences and confidence intervals unavailable. No inference of no-improvement or equivalence is justified. Per-category paired effects are likewise unavailable. The implemented analysis retains family clustering,10,000seeded bootstrap draws,2500draw length-adjusted sensitivity and category/topic diagnostics for valid paired data. Here, length-adjusted quality and natural-completion quality analyses are not estimable.

Repetition4grams, word-range checks and personal-history regexes are descriptive diagnostics. Three base outputs trigger the personal-history regex; this is neither an exhaustive biography audit nor evidence those statements are false. No validated factual-support scores exist. Topic drift, natural conclusion quality and detailed format adherence require reliable scoring/manual review; they are not supplied by EOS or word counts. Representative raw examples are in examples.md.

The historical audit confirmed a specific nonliteral-quote failure in EXP010, source-support inconsistencies and insufficient separation of style from same-topic reference content. These motivate targeted channel calibration; they do not erase historical outputs or prove that the established evaluator is globally invalid. New channel scores would not be directly interchangeable with historical rubrics.

## Historical comparison and next step

Registered historical evidence is summarized in historical_comparison.md. The relabeled model had21,377training rows,2epochs and2,674optimizer steps; EXP010 had384whole documents once,24steps and307,609supervised tokens. Exact historical relabel supervised-token exposure is unavailable. Source composition, context-dependent instructions and generation conditions differ. Its earlier measured stopping improvements remain useful in their original comparisons. EXP011 cannot isolate document length or compare the relabeled adapter directly.

Next evaluation work: retain all48base cells. After a fresh resource check passes12GiB, use a new uniquely labeled pilot attempt; never overwrite fixed_M0_v2 or rerun the completed base job. Continue the frozen completion-aware subset only under the same gates. No automatic resource retry is performed now. Separately version an explicit ending enum/structured schema and calibrate it before rescoring; validate advice-versus-biographical-claim handling and style/topic/length construct validity with independent human ratings. Do not tune controls against observed model comparisons. No full-corpus training, dependency installation, adapter modification, deployment or commit is authorized by this report.

## Evidence paths

- config/resource_policy_v2.json; raw/resource_revision_v2.json; raw/execution_v2_identity.json
- raw/jobs/calibration/preflight.json and status.json (original preserved failure)
- raw/jobs/calibration_attempt02/ (preserved filter false-positive evidence)
- raw/jobs/calibration_attempt03/ (completed calibration execution)
- raw/jobs/fixed_M1_v2/ (completed base job)
- raw/jobs/fixed_M0_v2/preflight.json and status.json (actual12GiB blocker)
- metrics/calibration_gate.json; calibration_execution.json; raw/calibration/
- metrics/generation_integrity.json; results.json; response_features.json
- raw/generations/fixed/M1/; raw/scores/; examples.md
- metrics/preservation_check_final.json; raw/project_check_final.json; raw/manifest_check_final.json
