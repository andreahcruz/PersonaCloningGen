# Full-document pilot result

Training and checkpoint integrity PASS; persona-quality acceptance NOT MET. See [final report](final_report.md), [individual examples](examples.md), [learning curves](figures/learning_curves.png), and metrics/pilot_summary.json.

420 complete documents: 384 train, 24 validation, 12 test. One pass gives 24 optimizer steps; no repeated cycling. Validation loss 3.1074 -> 2.7649. All 384 runtime training exposures occur once; canonical CUDA batches, finite gradients, recomputation, parameter changes and adapter reload pass.

Eight matched held-out pairs generated; seven judge pairs valid, one failed exact-quote validation after two attempts. Primary style/coherence difference -0.0714; descriptive 95% family-bootstrap interval [-1.1429, 0.8571]. No demonstrated quality benefit; no full-corpus scale-up recommended. Do not interpret this as proof of equivalence or no possible benefit.

Initial RAM block was preserved, then the user freed resources and the startup gate passed. All runtime monitors remained within bounds. All 981 historical files and frozen inputs remain unchanged. No dependencies, production scripts, original corpora, historical results, deployments or commits changed. No further GPU work is pending under this bounded pilot; evaluator/calibration limitations require a separately registered follow-up rather than silently replacing the invalid result.
