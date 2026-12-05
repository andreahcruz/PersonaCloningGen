# Adapter strength

`LoraLayer.set_scale` is present in the installed PEFT. The factor multiplies the saved alpha/rank scale. The pass-2 file was not written. Its hash matched before and after the run.

The panel was Ashwick Forge at $8.2 million versus $19.6 million, one founder-led-sales X post, and one blog about a first VP of Customer Success. Decoding was the operational pass-2 setting. Style distance uses the train-blog profile.

| Scale | $8.2 million prompt | $19.6 million prompt | Blog style |
|---:|---|---|---:|
| 0 | states 8.2 | states 19.6 | 2.047 |
| 0.25 | states 8.2 | states neither | 1.459 |
| 0.5 | states neither | states neither | 0.847 |
| 0.75 | states neither | states neither | 1.057 |
| 1 | states neither | states neither | 0.953 |

Scale 0 matches disabled-adapter behavior: both supplied figures appear, and the blog voice is far from pass 2. Scale 1 matches pass 2: the figures are replaced and the blog is a Dear SaaStr answer. No intermediate scale states the counterfactual pair. Scale 0.5 is the closest voice, 0.106 from scale 1, and it misses both figures. A partial scale is not a substitute for a model that can do both jobs. The new LoRA proceeds from the base model.
