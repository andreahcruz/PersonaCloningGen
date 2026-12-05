# DPO research synthesis

Date 2026-11-29. Standalone adapter training is closed. No repair run and no persona or retrieval combination is authorized. Checkpoint 250 remains the formal selection until an explicit review of the independent panel.

The development panel used below is the reused 24-title set. An interval containing zero is unresolved. The 1e-3 absolute gradient test and the 0.01 relative-L2 gate remain failed. The Qwen completion judge is not a gate.

## What was run

Small-scale preference optimization produced the original 12-pair, 896-token DPO adapter, directory hash `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025`. On the development panel its style and perspective advantages over checkpoint 250 both excluded zero in the earlier comparison: −0.067 [−0.121, −0.023] and −0.142 [−0.225, −0.058]. That comparison is not the independent selection.

Direct full-document DPO, termination preferences, length-normalized DPO, and combined DPO plus SFT did not replace it. Combined DPO plus SFT made full-article style worse than matched full-document DPO, and that interval excluded zero. The 512-pair scale-up was declined before it was built. The 128-pair run at 5e-6 did not separate from the 12-pair full-document arm. The lower learning rate 5e-7 was locked because it did not show the prespecified deterioration. Its style and perspective contrasts with checkpoint 250 include zero.

Full-blog DPO trained both passes in one process over all 1,577 pairs. Pass 1 perspective versus checkpoint 250 is −0.115 [−0.212, −0.024]. Pass 2 gave that perspective gain back: +0.106 [+0.026, +0.203] versus pass 1. Pass 1 is a finalist. Pass 2 is not.

CP250-matched multitask DPO used the frozen 4,000-pair set, hash `57b3427ee926605fcfa65cd309657cc4c70ce6058abeb30502df059551101c6e`. Pass 2, hash `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a`, has style −0.119 [−0.240, −0.037] versus checkpoint 250. Perspective includes zero. Pass 3 restored the Adam state, kept the learning rate at 5e-7, and then lost both primary metrics to pass 2, with intervals excluding zero. Passes 4 and 5 were not run. Pass 3 is preserved and is not a finalist. The resume audit found no implementation defect. The cause of the pass-3 draft change was not isolated. X-gradient dominance was not supported.

## Independent panel

A new public corpus was acquired outside the repository. 440 Jason Lemkin byline families survived the exclusion audit. The frozen draw kept 64 for this selection and reserved 376. All 512 drafts were generated and scored. Each of the original 12-pair adapter, full-blog pass 1, and multitask pass 2 meets the frozen replacement rule against checkpoint 250. Pairwise primary contrasts do not establish one of those three as superior to both others. The recommendation leaves that tie unresolved and does not change the formal lock. Details are in `FINAL_ADAPTER_SELECTION_RESULTS.md` and `FINAL_ADAPTER_SELECTION_RECOMMENDATION.md`.

October Relabeled SFT weights exist at `host_finetune/output/lemkin_lora_relabel`. They were not evaluated under the locked 2,008-token contract, so they are not added to this selection. Unmodified Llama remains a reference arm from earlier development runs, not a fifth finalist.
