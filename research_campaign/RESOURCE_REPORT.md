# Resources

C: has 0.91 GB free. D: has 85.1 GB free. E: has 1221.95 GB free. New AuthorMix and Critique-Post-Edit weights are on D:. The GITenberg downloads are the two book files, not the Gutenberg corpus. The 14B GRM was not downloaded.

Checkpoint 250 is unchanged: `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

ASTRAPOP, recorded without new training: SFT `16ef5168eac5402e864479a35b579e03d13dd6fabf7531d727a4cae3ce694811`, reward-ranked DPO `98eafe63e7396ddc729b1c915dfb6c0324fd1713adb0b09ef6686adb303f7025`. The full reward was rejected because fragments outscored sentences. The toward-only length penalty was accepted. Twenty-nine preference pairs were kept. The DPO step used beta 0.5 and learning rate 2e-6. The watched-weight L1 change was 0.112 and the loss moved from 0.6931 to 0.7909. The logs do not store per-step log-probability margins. All 16 greedy outputs match the SFT reference. Embeddings are Wegmann STYLE, not LUAR.

RAFT, recorded without new training: sentence oracle-word overlap 0.825 versus 0.696, distractor overlap 0.013 versus 0.191. On four development titles the same adapter is farther in style, 1.322 versus 0.604 for checkpoint 250 without notes. It is not in the generation pipeline.

AuthorMix trained Twain `a637c77d037495d620059596f4e6c09ac49e004018be3658efba2415b6253408` and Austen `b343ef1583147c450b5e9a5a270cd5f0662b1640b9484940a1faac14b81bae34`. Critique-Post-Edit saved hybrid `670641bdf9cc4c89da08f04cf3e6f59b03ca8e6fbda7485286c38357e970dced`, PPO control `36d469830728b350fa4fbbabb1d1da0bfb042f4304880c52d90b7f971a868b12`, and refresh `3311072ccef36e8a9477f93f94a048cdc39301838a4d09b01711497ea10c4427`.

No further workstation method is queued. The six untested workstation entries in the status matrix need their own paper objectives before a run.
