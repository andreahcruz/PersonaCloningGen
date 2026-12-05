# Critique-Post-Edit results

Two train-only titles, greedy, 48 new tokens. The policy started from checkpoint 250 and was saved as a new adapter. Checkpoint 250 remains `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

| Step | Scores | Gradient norm | Watched-weight L1 delta | Adapter |
| --- | --- | ---: | ---: | --- |
| Hybrid | originals 4 and 4; revisions 0 and 5 | 13.31 | 0.535 | `670641bdf9cc4c89da08f04cf3e6f59b03ca8e6fbda7485286c38357e970dced` |
| Ordinary PPO | the same original scores, no revision term | 23.73 | 0.534 | `36d469830728b350fa4fbbabb1d1da0bfb042f4304880c52d90b7f971a868b12` |
| Refresh from the hybrid adapter | original 4, revision 5 | 33.67 | 0.544 | `3311072ccef36e8a9477f93f94a048cdc39301838a4d09b01711497ea10c4427` |

The first critique was the number 4 followed by a sentence copied from the draft. The revision score of 0 is the critic's literal reply, not a missing parse. No development-panel article was generated, so this run does not say whether the update moves Lemkin style. It shows that the hybrid objective and the matched PPO control both produce nonzero gradients and move a separate adapter.
