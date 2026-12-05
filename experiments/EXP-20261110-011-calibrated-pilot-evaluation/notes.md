# EXP011 CPU readiness and blocked execution report

Status: CPU TESTED; GPU evaluation NOT MEASURED. The fresh post-user-reply startup check found 12.4140 GiB available host RAM, below the required 16 GiB. No worker, judge call, generation or model loading was launched. No other Python processes were detected. Device usage was 1,995 MiB of 16,303 MiB; disk free was approximately 4.30 GiB, only slightly above the 4 GiB floor. No applications were terminated. Exact evidence: `raw/jobs/calibration/preflight.json` and `status.json`.

## Completed preparation

- Registered task FT-EVAL-CAL-01 and DEC-025; isolated EXP011 outputs.
- Frozen 48 distinct original-test families, eight each across six requested task categories. EXP010 families, known gold/excluded families and conservatively detected near duplicates are excluded. Nine separate original-validation style anchors are isolated from generation. See `config/suite.jsonl`, `style_anchors.json`, `raw/provenance.json` and `metrics/preparation.json`.
- Frozen matched base/pilot prompts, per-case paired seeds, generation settings and unchanged adapter identity. Fixed-budget comparison: 96 response cells. Completion-aware subset: 24 additional response cells across 12 of the same families. These are 48 independent families, not 60. No generated responses yet.
- Separate style, quality and factual-support judge channels; exact claim IDs avoid requiring the judge to reconstruct quoted candidate substrings. Source absence yields unverifiable, not contradicted. Frozen 20 agent-reviewed functional calibration controls gate channels individually. These controls are not independent human-rating validation. Calibration has not run.
- Eleven CPU tests passed; evidence `raw/cpu_tests.log`. This validates fixture/schema/isolation logic, not actual inference or judge reliability.

## Historical reliability audit

`metrics/reliability_audit.json` preserves the detailed evidence. EXP010's invalid pair remained invalid after two calls because evidence quotes were not literal candidate substrings. Some differences normalize away; one reconstructed passage still does not, so relaxing whitespace validation alone would not resolve the defect safely.

The previous combined judge evaluated style against same-topic reference content, so style independence is unestablished. Seven valid pairs cannot establish length bias: descriptive correlations are confounded. Cap termination differed and was not provided to that judge. Historical stopping records combine EOT/EOS and omit raw generated token IDs, preventing exact retrospective separation. Generation code kept reference text out of model input. Judge A/B inputs were anonymous, while the operator was not blinded. A factual-support counterexample also undermines treating old ordinal support scores as verified accuracy. No historical results were changed.

## Pending work and limits

All calibration, expanded generation, full-suite scoring, uncertainty/length sensitivity analyses and recommendation A/B/C/D remain pending. No new persona-quality conclusion or effect estimate is available. The prior eight-pair result remains exploratory; preparation does not demonstrate a benefit.

After resources pass, preserve the failed `calibration` job directory and use a fresh guard label such as `calibration_attempt02` with the same frozen judge/configuration. Run calibration first; execute only passing score channels and explicitly retain missing/failed cells. Each generation job must also pass the resource gate. Resume existing atomic completed cells rather than duplicate them. Do not weaken gates or tune calibration thresholds from observed outputs. Full-suite orchestration/statistical report implementation remains to be completed under the frozen protocol.

No training, weight changes, dependency changes, deployment, full-corpus run or commit occurred.

## Approved resource-v2 continuation (2026-11-11)

The earlier CPU-only blocked snapshot above is historical within this run. See final_report.md for current partial measured status:calibration executed butall3gatesfailed;48base fixed outputs PASS;pilotstartupRAM10.43GiB<12GiB;72missing;0matchedpairs. Original failedattempts andfrozeninputs unchanged. No automaticretry/training/weight/dependency/commit changes.
