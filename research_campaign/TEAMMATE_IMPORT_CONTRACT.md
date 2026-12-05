# Teammate import contract

The registry has 15 teammate-owned methods. Old status numbers are not evidence that a method is finished. This workstation will not reimplement them.

A result can enter the final comparison only as a completed package with these fields:

1. Paper identity, including the local PDF or bibliographic record.
2. What was implemented, in enough detail to distinguish the paper from the local code.
3. Model name and the pinned base, if a generator was used.
4. Adapter or checkpoint hash, or an explicit statement that no weights were trained.
5. Data split, source-family ids, and a statement of whether validation, confirmation, or the 32-topic test was read.
6. Training configuration, or a statement that there was no training.
7. Evaluation configuration: prompt, decoding, budget, seed, retrieval, and persona.
8. Raw generations, one row per title, with the topic id.
9. Metric results computed with the frozen October functions, plus any method-specific score kept separate.
10. Deviations from the paper.
11. Hardware, runtime, and peak memory.
12. Limitations still attached to the result.

Missing fields keep the package out. A gradient check, a download failure, or a composition test does not count as a generation result.

## Compatibility with checkpoint 250

A teammate generator can be compared only when all of these hold:

- The task is full-article blog generation under the locked prompt and decoding in `FINAL_CANDIDATE_LOCK.json`.
- The same titles are used for every arm, and those titles are not the consumed 32-topic test or the reserved confirmation topics.
- Retrieval and persona are off unless the arm's own claim is a retrieval or persona claim, in which case checkpoint 250 is also run with that same context.
- The scorer imports `host_finetune.voice_distance` and does not edit it.
- The package reports paired differences against checkpoint 250 on a panel that was not used to choose the teammate's hyperparameters.

## Roles in the current registry

| Role | Methods | Workstation recommendation |
| --- | --- | --- |
| Standalone generators | CharacterBot, CharLoRA, GLASS, DSPA, PerFine | No completed package. Do not combine. |
| Retrieval components | PersonaRAG, RAGs-to-Style, LightRAG, Ontology | The workstation RAGs screen did not move full-article style closer. LightRAG remains a separate Model F path. Do not add them to the style comparison until a package shows a benefit on the same contract. |
| Prompting strategies | Chen, Elicit, ZeroStylus, LOGIC | No completed package. |
| Persona representations | Persona-Plug, APR | No trained adapter. APR has an eight-row attribution sample only. |
| Fine-tuned adapters | none completed under this contract | The teammate list does not currently contain a hashed adapter ready for the locked comparison. |
| Auxiliary evaluators | none designated | A teammate metric stays separate from October style and perspective. |

No combination experiment is recommended. None of the 15 methods has a demonstrated full-article benefit against checkpoint 250 under the locked contract.
