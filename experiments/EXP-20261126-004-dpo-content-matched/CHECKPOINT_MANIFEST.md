# Content-matched DPO checkpoints

Checkpoint 250 was unchanged at the end of training. Its file hash remains `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. No adapter is selected from this run.

| Step | Adapter directory hash | Optimizer hash |
| --- | --- | --- |
| 6 | `26c6c3a4d50f2e2551eab1eb39b86bf262dec0027adbae2b217a3096ce5cdaf8` | `3decf685805930d889091bb2d172b4e2f5484a740481b2a9456a9392cd55e978` |
| 12 | `599f9a52d6f94f97eb46d37f503b07e3ab29053df4bb91960950ca565ac3499f` | `a9797c787426189dfd0c7cff5a2fff6780838bef1999b74db0272f9c9f5e31df` |
| 18 | `bd52f65a04852d103a3929bfc541e82758c8b3b67cb00df4bd48731f9341058c` | `aedf2837b501377a5f67c6060ddc517f658c69749f3f57d004e3ee7e648e6097` |
| 24 | `44d190d726d81a77c089c9b690008dde99a7d0b1c747fd04c4c1a467f7e3a9be` | `bb81b51bf13e3be3b92b6cfc5c7b68ef777a882b7d30e782a8d794838d09d80b` |

Files are under `raw/step_06`, `raw/step_12`, `raw/step_18`, and `raw/step_24`. Each directory has the adapter, `optimizer.pt`, and `rng.pt`.
