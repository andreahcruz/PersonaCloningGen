# Prospective adapter selection

Production training stops here. Checkpoint 250 stays formally selected until an independent review. This document does not select a winner. The development panel used for every DPO comparison below is reused and is not the selection set. The confirmation topic file and the 30-topic gold file were not opened for this protocol.

## Inventory

| Candidate | Identity | Development evidence on the reused panel |
| --- | --- | --- |
| Checkpoint 250 | `11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed` | Locked baseline. Style 0.659, perspective 0.549, 860 words. |
| Original 12-pair DPO | directory hash `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025` | Style and perspective versus checkpoint 250 excluded zero in an earlier comparison: −0.067 [−0.121, −0.023] and −0.142 [−0.225, −0.058]. |
| 5e-7 128-pair, step 256 | `4a701cba0120e5a6c719347eef87e58d420bfd507adcc238e125e0a75f2648d0` | Style and perspective versus the 5e-6 run and versus checkpoint 250 include zero. |
| Full-blog pass 1, step 1,577 | `ad9d4bca1c2894d739084be151dcda10c164742394c555ac9999538a6da4ca95` | Perspective versus checkpoint 250 −0.115 [−0.212, −0.024]. Style includes zero. |
| Full-blog pass 2, step 3,154 | `957016262fdfa23ca250db02f650dea45c0e7d93edc91e9b0763654e782b96a4` | Style and perspective versus checkpoint 250 include zero. Perspective versus pass 1 is farther and excludes zero. |
| Multitask pass 1, step 4,000 | `29f93e77481acb1e1dc2b3ea18ca5205ad0f430e68a0f68fdfd940c956bb5875` | Style and perspective versus checkpoint 250 include zero. Perspective versus the original adapter is farther and excludes zero. |
| Multitask pass 2, step 8,000 | `18ce6586113a4a64a7031f25d3d4ee0d864d0b317b0e6564a40bdee546dbb13a` | Style versus checkpoint 250 −0.119 [−0.240, −0.037]. Perspective includes zero. This remains the multitask slot. |
| Multitask pass 3, step 12,000 | `3d89ba07e755b9496f7abfa4939527a097c103a4f98afed9339b3c30173625de` | Style versus pass 2 +0.067 [+0.002, +0.131]. Perspective versus pass 2 +0.122 [+0.020, +0.223]. Both favor pass 2. Style versus checkpoint 250 includes zero. Preserved, not the multitask slot. |

October Relabeled SFT is not on this list. A matched full-article generation contract for it was not established. Unmodified Llama remains a reference arm from earlier runs and is not a personalization candidate. Historical variants outside this table stay research context.

## Who merits an independent panel

The independent comparison should include the locked baseline and the endpoints that already separated from it on a primary metric:

- Checkpoint 250.
- Original 12-pair DPO.
- Full-blog pass 1.
- Multitask pass 2.

The 5e-7 128-pair adapter, full-blog pass 2, and multitask pass 1 stay in the inventory. Their primary contrasts with checkpoint 250 include zero, so they do not earn a place on the first independent panel. Multitask pass 3 also stays in the inventory and does not replace pass 2. The continuation rule failed on both primary metrics, so passes 4 and 5 were not started. The final training step is not preferred merely because it received more updates. Full-blog pass 2 is the case where more training made perspective worse. Multitask pass 3 is the case where another pass made both primary metrics worse than pass 2.

Existing audits found no development or confirmation identifier in the checkpoint-250 training slice or in the 1,577-family blog set. Those confirmation families were not read again here. They are the prospective independent set if a later review confirms they remain unused by every shortlisted adapter. The gold file stays closed.

## Decision rule for that future panel

Use the locked full-article generation contract and the unchanged October style and perspective evaluators. Paired bootstrap seed 298.

A candidate can replace checkpoint 250 only when full-article style is closer and that interval excludes zero, and perspective is not farther by an interval that excludes zero. Perspective may include zero. That is preservation, not a demand that perspective itself improve. Secondary metrics, including length, citations, source overlap, digits, repetition, and sentence-final punctuation, do not all have to improve. Grounding stays secondary. Sentence-final punctuation is descriptive. An interval that contains zero is unresolved, not equivalence. Training loss is not article quality. The Qwen judge is not a gate.

No social-writing claim is made from the blog panel. This protocol does not start another training run.

## Frozen on 2026-11-29, before any independent draft

The confirmation panel was consumed by `EXP-20261126-001` and stays closed. The 32-topic test and the 30-topic gold file stay closed. They are exclusion lists only. They are not the independent panel.

The four finalists are checkpoint 250, the original 12-pair DPO adapter, full-blog pass 1, and multitask pass 2. Identities are in `FINAL_STANDALONE_CANDIDATES.json`. Multitask pass 3 is preserved and excluded.

Generation uses the locked contract: one user instruction, "Write a blog post in the style of Jason Lemkin about: {title}", temperature 0.7, top-p 0.9, repetition penalty 1.15, 2,008 new tokens. Persona, format, dense retrieval, LightRAG, steering, and revision stay off. Each title has two seeds, `298000 + panel_index` and that seed plus 100003. The same seeds are used for all four finalists. A family is the statistical unit. The two seeds are averaged within the family before the paired difference. The interval is a family bootstrap with seed 298. Seed-to-seed variability is reported separately and is not a second sample size.

A finalist replaces checkpoint 250 only when its family-averaged full-article style difference is −0.025 or lower and that 95% interval lies entirely below zero, and its perspective difference is not above +0.05 and does not have an interval entirely above zero. Perspective may include zero or be closer. That perspective line is a practical preservation tolerance, not a noninferiority proof. Only these two contrasts against checkpoint 250 are decision contrasts. Contrasts among the other finalists are reported and cannot create a second promotion. Secondary metrics, including the incomplete-ending diagnostic, do not promote or reject an adapter. The diagnostic stays descriptive. The Qwen judge is not used.

The independent panel is 48 titles when 64 to 79 eligible new families exist, and 64 titles when at least 80 exist. `Random(29848)` shuffles eligible URLs after sorting. The remainder is reserved and is not generated. Fewer than 64 eligible families stops the evaluation before any draft. The October style profile is not refit on the new articles.
