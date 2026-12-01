# Local ontology v3 relay smoke

Question: does the published automatic-eligibility release work through the
built Next.js relay, and does a supported draft remain within the evidence?
The release and Chroma v2 package were checksum-verified before the calls.
These are runtime smoke tests, not a five-method comparison.

- Status relay: `ready`, 21,193 v2 rows, 1 human-approved and 4 automatically
  checked eligible claims.
- Unsupported pet-insurance LinkedIn request: `insufficient_evidence`, draft
  null, audit `writer_called=false`. Raw audit is in `raw/`.
- Supported price-strategy X request: `complete`, 27 words, 8,627 ms, finish
  reason `stop`; deterministic format checks passed. The sole selected claim
  says Lemkin discourages *raising prices as a growth strategy*. The draft's
  extra statements that the founder has run out of ideas and that increases
  will backfire lack support in the selected evidence. This is a **failed
  evidence-faithfulness sample**, despite the API's completion status. The
  exact draft, selected evidence, prompt hash, settings, and timing remain in
  the raw audit.
- Development retrieval-only run: 3/24 questions had any eligible evidence;
  0/24 reached the three-claim blog floor; 24/24 would refuse; 0 retrieval
  errors. Its raw per-question rows are in `metrics/development-coverage.json`.

No new source data, split, gold answer, model, or Chroma index was modified.
No AWS resources were changed. Neither the runtime smoke nor deterministic
checks are a correctness or source-faithfulness accuracy estimate.
