# Next-stage recommendation

The decision rule was written in `research_campaign/DPO_SCALING_128_PROTOCOL.md` before development scoring. It asks for a mean improvement of about 0.05 on full-article style or perspective against the 12-pair full-document adapter, with the other primary metric not worse by 0.05, and with step 128 not reversing the improving metric. The threshold is descriptive. It is not a noninferiority test.

Step 256 style is -0.020 and perspective is +0.031. Neither reaches -0.05. Both intervals include zero. Step 128 style is -0.017 and perspective is +0.076. The rule declines a 512-pair run.

The training record points the same way for a different reason. Loss was below 0.001 from step 6, and the preference panel was nearly unchanged from step 32 to step 256. Additional pairs of this construction are separated before they are trained. A 512-pair run with two passes would raise diversity and step count again, on the same reused 24 titles. It would not separate dataset size from exposure, and it would not supply an independent article-quality measurement. Loss going to zero is not a reason to continue.

The 512-pair ranking already exists in `experiments/EXP-20261127-005-dpo-scale-128/raw/nested_ranking.jsonl`. It is not authorized. No further rejection generation is authorized.
