# Planned-inference results

The 24 development titles received one greedy plan from the local instruct model. The planner saw the title only. All 24 plans passed the predeclared length and title-word overlap checks. Topic-drift count was 0 under that rule. The same plan string was used for checkpoint 250, the title continuation, and the content continuation. Arm A and the two title-prompt continuation drafts were copied from `EXP-20261122-005` and were not regenerated.

This is an adapted planned-generation comparison. It is not a LongForm or Panza reproduction. The plans are title expansions, not instructions reconstructed from article bodies.

Paired differences are the second arm minus the first. Lower style and perspective distances are closer to the reference. Seed 298.

## Means

| Arm | Full style | Perspective | Topic coverage | Words | Sentence-final |
| --- | ---: | ---: | ---: | ---: | ---: |
| Checkpoint 250, title prompt | 0.622 | 0.452 | 0.811 | 714 | 0.500 |
| Checkpoint 250, plan | 0.642 | 0.613 | 0.752 | 531 | 0.542 |
| Title adapter, title prompt | 0.641 | 0.534 | 0.874 | 876 | 0.500 |
| Title adapter, plan | 0.633 | 0.587 | 0.767 | 742 | 0.542 |
| Content adapter, title prompt | 0.622 | 0.602 | 0.827 | 497 | 0.458 |
| Content adapter, plan | 0.719 | 0.627 | 0.680 | 384 | 0.500 |

## Does the plan improve either adapter?

No. Against checkpoint 250’s original title prompt, the title adapter with the plan changes full style by +0.011 (interval −0.099 to +0.125) and perspective by +0.135 (interval +0.030 to +0.239). The content adapter with the plan changes full style by +0.097 (interval −0.019 to +0.238), perspective by +0.175 (interval +0.053 to +0.300), and topic coverage by −0.132 (interval −0.232 to −0.029). Words fall by 330 (interval −544 to −121).

The same plan on checkpoint 250 itself changes full style by +0.019 (interval −0.079 to +0.114) and perspective by +0.161 (interval +0.000 to +0.343).

## Does the content adapter behave differently with the plan?

Yes, but not as a style improvement. Against its own copied title-prompt drafts, the plan changes full style by +0.097 (interval −0.011 to +0.227) and topic coverage by −0.148 (interval −0.236 to −0.059). Under the shared plan, the content adapter is 358 words shorter than the title adapter (interval −585 to −128). Style between those two plan arms differs by +0.085 (interval −0.059 to +0.224).

## Qualitative sample

Indexes 0, 8, and 16 were fixed before generation. The overlap check passes because each plan repeats the title. The added points still leave the title. The lost-generation plan adds blockchain and the metaverse. The Mailchimp content-adapter draft becomes a tweeted event recap with an “$8K / month” claim and a SaaStr Fund customer claim. The VP draft from the content adapter invents the interview question “what you’d be doing in my first 30 days.” These are observations, not extra scores.

## Fidelity

The content adapter was trained on article-derived instructions and evaluated here on title-derived plans. A passing overlap check does not mean the plan carries the article’s claims. Checkpoint 250 remains the selected adapter.
