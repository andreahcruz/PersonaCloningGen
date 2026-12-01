# Rejected one-claim X prompt experiment

The only change for this run was a temporary, generic prompt rule when an X
request had exactly one eligible assertion. It added the following paragraph
before the format-specific Relabel prompt:

> ONE-CLAIM X RULE: There is only one eligible assertion. Write exactly three short sentences. The first states that assertion. The second and third may only restate its advice within the same scope. Do not infer a reason, consequence, personal judgment, or general rule from it. If a different factual point would be needed, repeat the assertion in different words instead.

The rule **failed**. The supported X draft said that price increases indicate
no new leads/customers and no product value. The sole retrieved claim supported
only that Lemkin discourages raising prices *as a growth strategy*. The added
explanations are unsupported by the selected evidence. The observable format
checks passed, demonstrating that they are not a factuality check. The prompt
code was reverted after this test; this experiment remains for audit and
should not be reported as a successful improvement.

The unsupported topic returned `insufficient_evidence` with no draft for all
four formats. Raw API results, retrieval pack, health response, and audit
sidecars are retained in `raw/`. No index, source, model, split, or AWS
resource was changed.
