# M-LOGIC — Long-form outline planning

Legacy handoff number 28. Canonical id: `M-LOGIC`.

## Research context

- The registry has no PDF. An arXiv query for `LOGIC` returned logic-programming titles, which were not used.
- A title-derived outline is not this method. `EXP-20261122-007` says its planner is not a LongForm or Panza reproduction, and it is not LOGIC either.
- Hypothesis: cannot be stated from a paper the project does not have.

## Current status

- Registry status 7. Accessibility failure.
- No code, dataset, or pilot belongs to this id.
- Reusable later: validation titles and the October scorer, after a paper is identified.

## Implementation

- Find the paper the earlier handoff meant. Store the PDF under `research_campaign/papers/` and add a registry row update in a separate change. Until that file exists, do not implement a planner under this id.
- There is no faithful algorithm to port and no justified Colab adaptation.
- Compute: none until the paper names its models.
- Initialization: unspecified. Do not default to checkpoint 250 and call the result LOGIC.

## Evaluation

- No comparison is authorized under this name.
- Failure: any generated outline labeled LOGIC.
- The smoke record stays `blocked`.

## Completion criteria

- Working implementation does not exist.
- The completed action for this package is the blocker record.
- Submit that record. A later paper acquisition is a new task.
