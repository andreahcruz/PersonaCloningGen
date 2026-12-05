# Deflation ablation

The learned content bases are the 96 QKV bases saved by EXP-20261123-007. They were not recomputed. Hooks stayed active during cached generation, as recorded in `FULL_LENGTH_EDITORS_RESULTS.md`.

Deflation only, compared with the pinned base on the same 24 titles:

- Full style +0.124, interval [−0.016, +0.260].
- First-200 style +0.158, interval [−0.014, +0.337].
- Perspective +0.007, interval [−0.132, +0.146].
- Topic, length, repetition, source overlap, and new digits all have intervals that include zero.

Removing the learned content directions from the base model, with no style adapter, does not move style or perspective. The mean style distance is slightly worse and the interval includes zero.

The training ablation is EDITORS minus the ordinary style adapter, which used the same rank, data, step count, loader, and prompt. That contrast is in `FULL_LENGTH_EDITORS_RESULTS.md`. Full style, first-200 style, and first-400 style intervals are below zero. Perspective moves in the same direction and its interval includes zero.

The style change is therefore tied to training the style adapter on deflated inputs. It is not produced by applying the projection at inference to the untouched base model.
