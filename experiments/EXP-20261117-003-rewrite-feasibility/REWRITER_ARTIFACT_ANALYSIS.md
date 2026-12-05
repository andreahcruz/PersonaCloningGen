# What a classifier could use

On the new 20, “However” is in 9 rewrites and in none of the sources. “Additionally” is in 2. A sentence begins with “It is” in 1. The prompt told the model not to add those, and the correction pass was asked again. They remain. `llama3.2` also adds “However” on `blog-007`, so the habit is not only a Qwen id string. It is a habit of this neutral-rewrite instruction.

Punctuation moves the same way as in the 150. Em dashes and ellipses get rarer. A classifier can use that shift. It is an author habit in the source and a deletion in the rewrite, which makes it look like style evidence when it is really the rewriter smoothing the text.

Length is not a shortcut on the Qwen 20. The hard length failures in this pilot are the Llama expansion of `x-019`, not the Qwen drafts.

Names and numbers still differ often enough to be shortcuts. Four of the 20 Qwen drafts are missing a two-word name. Currency, percent, or a multiplier still fails on `linkedin-004`, `linkedin-008`, `linkedin-015`, and `linkedin-036`. A classifier that keyed on a missing figure would be scoring fidelity, not voice.

The long shared run is the opposite shortcut. `blog-005` still shares 35 words, so “whichever side copies the other” separates some pairs without any author model. The mean run did fall from 11.0 to 7.9, so the instruction helped, and it did not make copying rare enough to ignore.

No single opening template covers the 20. The repeated piece is the connective and the flattened cadence, as in “I cannot express the frequency.” Those are properties of the negative-generation process. The author’s own signals in these passages are the em dash, the ellipsis, the “So” opening, and the contractions. The rewrites remove them and put “However” in their place.
