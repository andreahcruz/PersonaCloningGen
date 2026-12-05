# Independent selection recommendation

Date 2026-11-30. The formal candidate lock is unchanged. Checkpoint 250 remains the selected adapter until an explicit review of these results.

## What the frozen rule establishes

Each of the three alternatives meets the replacement rule against checkpoint 250. Full-article style is at least 0.025 closer, and each style interval lies entirely below zero. Perspective is not worse by more than 0.05, and no perspective interval lies entirely above zero. Perspective itself is not established as an improvement for full-blog pass 1 or multitask pass 2. The original adapter's perspective interval includes zero.

## What remains unresolved

The frozen rule does not rank the three alternatives. Their pairwise primary contrasts do not establish one adapter as superior to both of the others.

- Original DPO versus full-blog pass 1 includes zero on style and perspective.
- Original DPO versus multitask pass 2 includes zero on style and perspective.
- Multitask pass 2 is closer than full-blog pass 1 on full style, and that interval excludes zero. Their perspective interval includes zero.

Practical differences are not promotion gates. All three alternatives are longer and hit the 2,008-token cap more often than checkpoint 250, and those intervals exclude zero. Multitask pass 2 also has more citation artifacts than checkpoint 250 and than full-blog pass 1, and those intervals exclude zero. Its high-confidence incomplete count is 23/128 against 14/128 for checkpoint 250, but that paired interval includes zero. Seed-to-seed style gaps of about 0.08 to 0.10 are larger than several of the mean style gaps.

No single finalist is recommended as the replacement. A review that weights full-article style most heavily will see the largest separation at multitask pass 2, together with a resolved citation increase and an unresolved perspective contrast. A review that weights the earlier confirmation-era adapter will see original DPO also clear the frozen rule, with an unresolved perspective contrast that points closer and a citation contrast that includes zero. Those are tradeoffs. They are not a completed selection.

`FINAL_CANDIDATE_LOCK.json` was not edited. The 376 reserved families were not generated. No further training is authorized by this result.
