# Shortcuts and leakage

The family split held. The 150 passages are 150 source families. No family is in both the training partition and the development partition. Validation families, test families, recorded gold-overlap families, headline gold overlaps, and the 24 development-question families were excluded before sampling. The partition rule is the first byte of `sha256(group_id)` modulo 5, and it was applied before the rewrites were labeled.

The negative side does not carry an obvious format tag. The most common four-word rewrite opening appears once. The stock lines "overall" and "it is important" appear in 4 and 3 rewrites. That is not a boilerplate cue a classifier could use on its own.

Length is also a weak cue. The median rewrite is the same length as the passage, within the spread above. A classifier would not separate the sides by picking the longer text.

What a classifier could use instead is leftover source wording. A mean shared run of 10.8 words means many negatives still contain an authentic phrase. A bag-of-words model could score "authentic" by finding those phrases. That is source copying, not a style judgment. Thirteen rewrites also add number strings, so a numeric mismatch is available as another non-style cue on a minority of rows.

The suitable subset does not fix this. It has 15 pairs, 4 of them held out, and no suitable LinkedIn training pair. The frozen gate in `metrics/shortcuts.json` fails. Training on this file would fit a tiny, format-skewed set and would still be able to use residual phrases.

No metadata column, prompt, or partition name is included in the text a later model would see. The failure is the rewrite distribution, not a leaked label field.
