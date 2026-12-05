# Next executable methods

Statement-level filtering did not produce a training set. Methods that still need a paraphrase, a neutral statement, or an unvalidated reward were not started.

Teammate-owned, and not started here: M-APR, M-ZEROSTYLUS, M-PERSONARAG, M-RAGS-STYLE, M-LIGHTRAG, M-ONTOLOGY, M-CHEN-PROMPT, M-ELICIT, M-LOGIC, M-PERFINE.

Workstation methods that do not need those missing labels:

| Method | State |
|---|---|
| M-KONEN | Lambda 1.0 is already measured. A smaller lambda would be a new inference run. It was not started. |
| M-LIU-PEFT | Name masking is not implemented. It does not need neutral statements. |
| M-PATEL, M-MIRALLES | An embedder and an attribution score. Not generators, and not started. |
| M-DENSE, M-STYLEVECTOR, M-STYLEADAPTED, M-LONGFORM, M-TINYSTYLER inference | Already measured. Do not rerun those settings. |

Still blocked on supervision: M-EDITORS, M-TINYSTYLER fine-tune, M-RAFT, M-AUTHORMIX, M-DPO, M-ASTRA, M-CPE-RL, and M-CONTRAST-ABSTRACT. M-CHARLORA still needs a speaker-checked set. M-PPLUG and M-DSPA need models that are not local. M-GLASS has no paper.

The annotation packages are the next EDITORS, TinyStyler, and RAFT step. They are not a substitute for a completed experiment.
