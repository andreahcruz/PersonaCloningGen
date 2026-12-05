# Filtered-supervision protocol

This is a model-adapted preprocessing plan. It is not a reproduction of the EDITORS paper. The paper asks for 4 to 8 neutral statements per passage. The failed audits still use that rule. This experiment allows a document to contribute fewer than four statements, and it still requires each statement to be checked.

## Quality and budget

A statement may enter a training file only when a reader marks it neutral and a second reader, using the blind package, agrees. The second-reader sample is 30 statements drawn from documents that were not used to tune the extractor. At least 27 of those 30 must be accepted before any larger generation run.

The smallest diagnostic pilot is 100 accepted statements from at least 30 train documents. Repeated wording of the same fact does not count twice. The current 26 strings do not meet that budget.

## Coverage, rejection, and controls

Every accepted statement keeps its document id, the source span, and the modality. The eight frozen documents are the audit, not the training collection. Validation, confirmation, and the 32-topic test are not sources.

Incorrect, uncertain, and stylistically contaminated statements are rejected. A number that merely occurs somewhere in the passage is not acceptance.

If the budget is later met, the diagnostic LoRA uses the paper's next-token objective on the accepted statements, through Transformers and PEFT, on q, k, and v. The style comparison remains the four conditions already specified: base, deflation only, ordinary style LoRA, and style LoRA trained under deflation. Checkpoint 250 stays a reference and is not the initialization. That pilot was not run.
