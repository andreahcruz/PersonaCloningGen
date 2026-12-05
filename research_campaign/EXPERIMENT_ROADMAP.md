# Experiment roadmap

The 32-topic test in `EXP-20261121-008` has been spent. Development uses validation-owned titles only. October evaluators stay unchanged. One intervention per pilot.

## Wave A — measured

| Method | Outcome |
|---|---|
| Wegmann ranking | `EXP-20261122-001`. Centroid k=1 is constant. BM25 is not. Neither arm was promoted. |
| Chen prompts | Blocked. The three strings are not in the deposited arXiv v1 files. |
| Konen Equation 5 | `EXP-20261122-003`. Lambda 1.0 collapsed generation. Lambda 0 matched. |
| StyleVector audit | The existing negative screen stands for its configuration. Pairs also change content. Not rerun. |
| GLASS, LOGIC, PerFine | Search failed. No substitute was run. |

## Next session

1. Konen at layer 20 and lambda 0.25 on the same 12 validation titles. Smoke for an end-of-sequence token before the full panel. Do not overwrite the lambda-1.0 files.
2. Leave Chen blocked until Figure 1 and Table IV are actually recovered.
3. A claim-preserving neutral rewrite is the shared prerequisite for an EDITORS diagnostic LoRA and for a StyleVector repair. Do not train on the current neutral file.
4. LongForm reverse instructions can be drafted and inspected. Do not train until that inspection passes.
5. Panza, AuthorMix, DSPA, TinyStyler, and DPO stay blocked on the assets named in `NEXT_WAVE_EXECUTION_PLAN.md`.

Checkpoint 250 is not retrained in this order. A matched continuation control is reserved for a training wave whose data contract is already valid.
