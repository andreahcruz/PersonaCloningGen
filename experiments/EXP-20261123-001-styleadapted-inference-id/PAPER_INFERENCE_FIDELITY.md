# Paper inference fidelity

Read from the local StyleAdaptedLM PDF before any new draft in this experiment.

## Section 3.1

Training prepends a source identifier to each unstructured document. The news example is “News article written by [[BBC]].” The local training prefix was the blog analogue, `Blog post written by [[Jason Lemkin]].`

## Section 4.3.2

The paper’s stylistic evaluation uses dataset-specific prompts that name the source. The Enron prompt is “Write an email in the tone of [[email id]] for the email subject:”. The paper says similar prompts were used for Reddit, news, and marketing email. Validation subjects, comments, and notes come from the validation split.

## Section 5.3

The spelling and template examples show style appearing without an extra instruction such as “use British spelling.” Those prompts still belong to the paper’s source-specific evaluation setting. This section does not show that the source identifier can be omitted at inference.

## Section 5.4

The annotation ablation tests every model, including the model trained without annotations, with one prompt: “Write a [[news source]] news article. Use these notes to write the article. NOTES:”. The annotated model scores highest. The unannotated adapter still beats the untouched instruction model. The prompt names the source in every arm.

## What this experiment changes

`EXP-20261122-008` trained with the bracketed identifier and scored with “Write a blog post in the style of Jason Lemkin about: {title}”. That inference string does not contain `[[Jason Lemkin]]`.

This run does not retrain. The matched instruction is the blog analogue of the section 4.3.2 prompt. It does not use section 5.4 notes, because those notes would have to come from the held-out article. The continuation arm starts with the exact training prefix and is scored as continuation, not as a chat instruction.
