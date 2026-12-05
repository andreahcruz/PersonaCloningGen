# Handoff

Checkpoint 250 stays: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`. The expanded adapter stays at `ebea03073c08af1ff691ff8f10f72da3187fa331e6b514f5727d181592ce7585`. Do not start another training run from this diagnosis.

`experiments/EXP-20261116-004-style-completion-diagnosis` reuses the frozen October comparison. The +0.034 style gap is LinkedIn full text. Short EOS posts carry it. The first 100 words of long LinkedIn pairs move about +0.008, and the fixed-length interval includes zero. The +0.142 completion gain is 17 net cells: 9 LinkedIn, 6 talk, 2 X, and 0 blog. Blog completion is still limited by the 768-token ceiling.

A 20-generation development pilot on checkpoint 250 did not support a complete-sentence instruction or a 200-token LinkedIn ceiling. Both made sentence-final rate worse. The complete-sentence line drifted toward hashtag endings.

The CUDA cache release in `EXP-20261116-003/config/train.py` stays. It reclaimed about 7 GiB of unused reservation at optimizer boundaries. No hardware setting was changed.

The only next check worth authorizing is a development-only sentence-boundary trim of checkpoint 250 drafts under the unchanged prompt and ceilings. It has not been run.
