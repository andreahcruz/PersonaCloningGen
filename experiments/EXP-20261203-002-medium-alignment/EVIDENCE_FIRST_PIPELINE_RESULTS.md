# Evidence-first pipeline

Status: the checker is implemented and exercised. No generator has been run through the pipeline. No repair stage was applied. Nothing here is an installed route.

## Stages that exist

1. The development benchmark already names required amounts and forbidden amounts. It was registered before any new generation. There are 16 items, all counterfactual figure swaps from EXP-20261201-006. They are development items, not the independent set.
2. `config/check_evidence.py` compares a draft with that ledger. A required amount must appear after whitespace is removed and case is folded. A forbidden amount must not. Any other dollar-like token is listed as an amount outside the required list. The script does not rewrite the draft.

## Measured checker behavior

| Check | Result |
|---|---|
| Registered edited targets found | 16/16 |
| Those targets contain the required amount and omit every forbidden amount | 16/16 |
| Replacing the required amount with the forbidden amount is caught | 16/16 |
| Deleting the required amount is caught | 16/16 |
| Appending an invented `$999b` is flagged as outside the required list | 16/16 |
| New model generations scored by this checker script | 0 |
| Development generations scored by value match | 160, in `GROUNDED_ARCHITECTURE_RESULTS.csv` |

The reference pass does not mean every other number in those targets is supported. The edited posts still contain dollar figures that were not the swapped value. The checker lists those figures. It does not delete them.

## Stages that were not run

Retrieval was not called. No evidence ledger was assembled for a new draft. No claim extractor ran on a model generation. No repair pass ran. A failed check therefore has no repaired substitute, because there was no generation to repair.

The development generations are now scored. When the amount is only in the rendered fact contract, recall is 0/16 for the base model, step 735, and both new long-form adapters. Pass 2 is 3/16 by value, and the inspected matches are not clean uses of the contract. Retrieval, claim extraction, and repair were not run.

The pipeline does not justify its extra stages on generation quality. The demonstrated piece is that the amount ledger catches a swap, an omission, and an invented figure on the 16 reference targets. The generators do not follow the fact contract.
