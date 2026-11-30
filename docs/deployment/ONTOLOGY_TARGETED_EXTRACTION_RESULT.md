# Ontology targeted extraction audit (2026-11-29)

This is a bounded development experiment, not an independent accuracy study or
new public release. All 24 admitted training-source articles were checked in
three groups of eight with a stricter, explicit-advice prompt. The original
69-candidate extraction, V7 decisions, and v8 release remain unchanged.

| Result | Count |
|---|---:|
| Admitted sources in second pass | 24 |
| New extraction candidates | 38 |
| Tentative automatic passes at extraction time | 4 |
| Same-source, same-quotation repeats of existing v8 passes | 3 |
| Novel tentative pass demoted by the corrected validator | 1 |
| Newly published eligible claims | 0 |

The novel tentative pass said Jason Lemkin *discourages relying solely on
in-person visits* to close deals. The quoted article instead says the data
shows you **do not need** to show up in person. Nonnecessity does not imply
discouragement. The semantic verifier incorrectly called the claim supported;
the new programmatic guard `nonnecessity_not_discouragement` sends it out of
automatic eligibility. A regression test preserves this failure case. The
other three passes repeat evidence already used by the four development-
screened claims, so they do not add meaningful breadth.

The candidate counts are recorded in
`experiments/EXP-20261129-022-ontology-targeted-advice-strict`,
`EXP-20261129-024-ontology-targeted-advice-remaining-a`, and
`EXP-20261129-025-ontology-targeted-advice-remaining-b`. The consolidated,
post-fix audit is `EXP-20261129-027-ontology-targeted-audit-v2/report.json`.
`EXP-20261129-021` is an earlier prompt iteration. `EXP-20261129-023` records
a sandbox-blocked preflight with no model calls; it was retained rather than
rewritten. The prompt text and response schema hash are saved with the later
two extraction runs. All candidates remain unpublished.

The current experimental release still has **one human-approved claim plus
four explicitly development-screened machine claims**. Real local retrieval
covered **3 of Kevin's 24 development questions**; the other 21 returned
insufficient ontology evidence. The target of 30 meaningful eligible claims
is not met. The existing four-predicate schema and conservative evidence rules
cannot represent many observations in these short articles as recommendations
without changing their meaning. Repeating extraction or weakening validation
would not be a defensible way to claim more coverage.

No five-method correctness/faithfulness comparison or AWS candidate release
is claimed here. Kevin's 24 development questions have no reviewed reference
answers, and the isolated local runtime lacks a common deployment of all five
methods. The 24-question coverage/refusal diagnostics are development evidence
only. The next bounded milestone is a common-runtime comparison with every
question and failure retained, followed by a separate AWS candidate check.

Reproduce the code checks with
`/private/tmp/298p-ontology-rag-test-venv/bin/python -m pytest -p no:cacheprovider -q`.
Result after the validator correction: **174 passed, 4 skipped**.
