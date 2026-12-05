# Context-aware curriculum audit

The matched pair uses the same 2,541 authentic long-form targets in the same order. Twenty-nine source rows were removed from both arms because the rendered pair did not fit in 2,048 tokens. The free arm is the user request only. The aware arm is `render(optional_medium_payload(medium, request))` from `generator-context.v1`. That payload is format guidance in `persona_guidance` plus the medium contract. It contains no required facts, no evidence, and no style examples. Each arm has 1,722,572 supervised tokens and 636 optimizer steps. Prompt tokens are 187,924 without the rendered context and 341,775 with it. Historical coverage guidance rows had the same output as the context-free row about 95 percent of the time, so this pair does not teach required-fact dependence.

Absent from the matched pair, and therefore not claimed as trained: persona-profile blocks in the inference wording, dense retrieval, style-example blocks in the inference wording, graph propositions, distractors, missing-information abstention, and combined arm-L context.

A separate development grounding file has 16 counterfactual prompts. Their edited targets contain the supplied figure and omit an original figure. Those rows are not in the matched training pair.

Source families are the coverage curriculum's train-owned rows. DEC-049 prompt strings were removed when present. The new protected reserve was not read.
