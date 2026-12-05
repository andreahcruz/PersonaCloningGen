# EXP011 continuation — targeted repairs and resource block

Continuation: `EXP-20261111-001-exp011-calibration-resume`, task FT-EVAL-CAL-01. Original EXP011 artifacts are preserved; this is not a rebuilt evaluation.

**Current status: CPU repairs TESTED; pinned-judge verification and missing generation BLOCKED before model loading.** The new preflight recorded 11.08 GiB available RAM, below the unchanged 12 GiB startup gate. No new judge call, model loading, generation, training, or weight change occurred. No application was closed, paging setting changed, dependency installed, or commit made.

## Calibration diagnosis and repair

Quality: the original prompt's example literally specified `"ending":"..."` and used an incomplete B example. All 16 invalid historical attempts copied the invalid ending placeholder. The validator correctly rejected it. New `config/judge_contract_v2.py` supplies complete, valid A/B examples and a JSON schema with explicit ending enums. Capped candidates allow only `censored`; uncapped candidates allow only the three original non-censored labels. The ordinal rubric and strict post-response validator remain unchanged. The schema is sent through the documented local Ollama `format` interface; see [official structured-output documentation](https://docs.ollama.com/capabilities/structured-outputs). CPU tests verify valid parsing and rejection of placeholders, wrong censor labels and boolean scores. **Actual compatibility with the pinned Qwen judge has not yet been tested**, because the resource gate prevented the request. Do not call the GPU repair validated.

Style: the original failed fixture compares one paragraph with that same paragraph plus new advice and a new rhetorical contrast, “A useful pattern beats a bigger spreadsheet.” This changes potential stylistic evidence, content and rhetorical structure as well as length. The fixture cannot establish a length-only bias. That does not prove its two scores should match. The original result, prompt, six controls and all acceptance thresholds remain intact. No failed gate was waived. `config/style_control_proposal.json` proposes independent review of matched short/long passages plus same-text and A/B-swap consistency controls; it is PROPOSED, not a tested replacement. Identical-text nulls would test consistency, not length invariance.

Facts: the new prompt first distinguishes advice/opinion/hypothetical language from assertions of actual events. An imperative is `not_applicable`; an unsupported dated first-person event is `unverifiable`. Explicit source conflict is still required for `contradicted`, and evidence is still required for `supported`. Four additional minimal-contrast checks cover imperative advice, first-person advice, an unverified event and a hypothetical. The original five factual controls and expectations are retained. The four categories and evidence rules are unchanged. CPU schema tests passed; semantic performance against Qwen remains unmeasured.

The new calibration contains all 20 original controls plus four factual controls. Original gates remain: at least95% valid, at least75% directional controls, and all invariance/topic/censor/factual controls correct. Added factual controls must also pass. These are agent-reviewed functional checks, **not independent human validation**. No thresholds were tuned against base/pilot outputs. Judge digest, seed, temperature, context, output limits and retry ceiling remain pinned. v2 results have a separate namespace and are not pooled with historical scores.

## Resource investigation: confirmed observations

The 12.414 GiB value belonged to an earlier blocked preflight. The actual completed base job began with **13.93 GiB** available RAM. Its last sample showed **8.01 GiB**. About2.13seconds later, after worker exit, the next preflight showed **10.43 GiB**.

Across those last two samples:

- Available physical RAM increased **2.42 GiB**.
- System commit decreased **9.45 GiB**.
- Device VRAM usage fell by **6,221 MiB**, approximately6.08GiB.

The base worker exited successfully; later checks found no model Python worker or loaded Ollama model. This is evidence of substantial resource release, not a worker left running. The remaining3.50GiB available-RAM difference relative to the base job's start cannot be attributed from those logs: they lack contemporaneous process-private and working-set measurements. No claim of a model leak or Firefox-only cause is supported.

The new preflight measured **11.08 GiB available RAM**, approximately45.3% system commit,4,096MiB device VRAM usage and6.47GiB free disk. Disk passed the4GiB floor plus512MiB output/cache/log reserve. No conflicting Python/model worker or loaded judge was detected. The supervisor itself used approximately32MiB working set and20MiB private commit. A separate15second CPU-only observation recorded natural memory variation and process snapshots without loading a model; it is not a model-reclamation test.

Current snapshots show private memory across multiple desktop applications, including browser and game processes. They do not reconstruct historical attribution. Private commit, working set and available physical RAM are different quantities; shared working sets must not be summed as unique RAM. `Pages Input/sec` includes file-backed hard-fault reads and is not solely page-file thrashing. See `metrics/resource_audit.json`, `raw/cpu_only_resource_observation.json` and the new preflight/process snapshot.

## Resource-conscious execution implementation

The new generation worker resolves cells across parent and continuation namespaces, refuses duplicates, reuses existing48base fixed cells and loads nothing for a completed arm. It can keep one model resident across that arm's missing fixed and completion-aware cases. Generation arguments are checked against the original AST; prompts, seeds, budgets and model identities are unchanged. New outputs go only into the continuation namespace.

The worker records before-load, after-load, before-cleanup and after-cleanup phases. Cleanup explicitly drops references, collects garbage and clears CUDA caches; process exit remains the reliable boundary for releasing retained Python/library state. These lifecycle actions are IMPLEMENTED, not yet measured on a new loaded model. The supervisor records worker private commit/working set and desktop process snapshots, then observes reclamation at0/1/3/5/10/15seconds after exit. Judge unloading remains separate from generation. No concurrent model residency or outer Python orchestration process is required.

All existing safety thresholds remain:12GiB startup for generation/judge,4GiB runtime RAM,1.5GiB GPU headroom,commit strictly below90%,existing paging and disk rules,30minutes/job. Only the owned worker can be terminated for a safety stop; ordinary applications remain open. No automatic retry follows this blocked attempt.

**Recommended future policy:** retain the current separate policies: the established16GiB training pre-start gate and provisional12GiB generation/judge gates. The historical data do not justify reducing any gate now. For convenience, use one model per job, reuse it for pending cells, and allow a bounded quiet reclamation interval before the next fresh startup check. New private-memory/recovery measurements can inform a separately reviewed workload-specific policy later. Do not treat waiting or CUDA cache clearing as proof that enough RAM will become available. No scheduling automation was created.

## Coverage, statistics and decision

- Fixed base: **48/48**, preserved and reused; no regeneration.
- Fixed pilot: **0/48**.
- Completion-aware: **0/24**.
- Total: **48/120**;72missing;0completed matched model pairs.
- Historical v1 calibration remains style5/6,quality1/9valid,facts4/5. New v2 calibration: **not run**, not failed or passed.

Style, coherence/organization, topic relevance, instruction adherence, personal-claim support and factual reliability have no new paired scores. Family-clustered effects and confidence intervals, length-adjusted sensitivity and fixed-versus-completion-aware effects are not estimable. No improvement, regression or equivalence claim follows. Existing base-only word-range/repetition/stopping diagnostics and representative examples remain in the parent report and `examples.md`; terminal tokens are not evidence of coherent conclusions. No new factual-support score was inferred from regex flags or reference absence.

**Decision: evaluation-first; no model-quality verdict.** Retain the previous recommendation to validate the evaluator before considering larger training. The current independent-topic persona objective remains appropriate; this block does not show that the task itself is wrong. The historical relabeled model findings remain preserved and are not a controlled document-length-only comparator.

## Resume point

After a fresh check satisfies the unchanged startup policy, invoke `config/guard_v3.py` with a new unique label and `config/judge_v2.py calibration`. Preserve `calibration_v2_attempt01`. Then run `config/calibration_gate_v2.py`; score only passing channels. Do not tune controls or rerun calibration opportunistically for a pass. The confounded style control still requires construct review, not a relaxed tolerance.

Missing-generation commands use `config/generation_v3.py M0` for the pilot's pending48fixed+12completion cells and `config/generation_v3.py M1` for the base's12completion cells, each inside a separate monitored guard job with a new label. The resolver reuses every completed cell. These commands were not launched because startup RAM was insufficient. Score files belong to the new versioned namespace; never replace the parent's failed-score records or mix rubrics silently. Analysis must retain prompt/seed pairing and source-family clustering, with the12shared completion families nested rather than counted as independent new families.

## Verification

Fourteen targeted CPU tests passed, including immutable old controls, unchanged generation calls, no completed-base regeneration, duplicate-namespace rejection, strict schema/censor/factual validation, memory-field parsing and unchanged resource boundaries. All historical protected hashes and frozen inputs are checked separately in `metrics/preservation.json`. Project and manifest checks are stored in `raw/`. Remaining GPU-only requirements: actual pinned-Qwen schema/semantic calibration, real model residency/reclamation,72missing outputs and any resulting valid paired scores.
