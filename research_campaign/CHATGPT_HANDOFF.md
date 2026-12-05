# Handoff

DEC-049 still closes the independent evaluation of the frozen system. It does not install a route. Pass 2 stays operational. Step 735 stays the unelected social candidate.

`experiments/EXP-20261203-001-independent-architecture-eval` has 495 valid generations and 45 missing-retrieval cells. Do not regenerate them. Do not rewrite the original assessment CSVs.

WAVE-C-77 is done. DEC-051 records three development LoRAs in `experiments/EXP-20261203-002-medium-alignment` and does not install them. The final X-only checkpoint finishes short X posts on an 8-prompt development panel. The matched long-form pair does not show a reliable benefit from rendered format guidance, and neither new long-form adapter uses a fact that appears only in the fact contract.

The research dashboard views A through I are the DEC-049 closeout. Views J through M are the separate development audit. Do not rebuild the page with the EXP-20261203-001 dashboard script. That script rewrites `research_dashboard/index.html` and would drop views J through M. Refresh the new views with:

`host_finetune\.venv\Scripts\python.exe -B experiments\EXP-20261203-002-medium-alignment\config\build_alignment_dashboard.py`

Do not open `NEW_PROTECTED_RESERVE.json` into a training decision. Do not launch `train_coverage.py`. Do not write into the pass 2 or step 735 directories. Do not start another DPO campaign from these results.
