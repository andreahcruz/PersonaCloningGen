# Adapted ASTRAPOP

The unpenalized Wegmann cosine in `EXP-20261125-004` is not this run. The paper's full reward, toward plus away plus the length penalty, was calibrated first. It preferred three-word fragments (1.129) and repeated text (1.307) over complete sentences (0.613), so it was not used for training.

The reward that passed calibration is the paper's community-task ablation: toward cosine minus the length penalty, alpha 0.5. Complete sentences score 0.105, fragments −0.062, punctuation −0.168, and the repeated catchphrase −0.242. The authorship vector is Wegmann STYLE, not LUAR. The paraphraser is the local PEGASUS model, not GPT-3.5.

The reference SFT adapter is `16ef5168eac5402e864479a35b579e03d13dd6fabf7531d727a4cae3ce694811`, 24 steps from a read-only copy of checkpoint 250. It saw 64 paraphrase-to-sentence pairs. The first gradient norm was 15.08. Peak memory was 10,387.2 MiB.

Twenty-nine preference pairs were built the way the official script builds them: two sampled rewrites, chosen by the higher reward. The DPO adapter is `98eafe63e7396ddc729b1c915dfb6c0324fd1713adb0b09ef6686adb303f7025`, 16 steps, beta 0.5, learning rate 2e-6. The first gradient norm was 135.5 and the watched weight moved by 0.112. Peak memory was 14,280.3 MiB. Checkpoint 250 stayed `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed`.

On 16 held-out paraphrases, October style is 3.756 for the paraphrase, 3.318 for SFT, and 3.318 for DPO. Perspective is 1.467, 1.277, and 1.277. Mean length is 13.7, 13.5, and 13.5 words. All 16 greedy DPO outputs match the SFT outputs. The preference update changed weights and did not change this decode. These short-sentence scores are not compared with checkpoint 250's full articles.
