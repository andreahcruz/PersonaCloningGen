# Factual repair

The pass-2 blog about Vesper Lane did not contain $6.4 million or 11 customers. Three repairs were tried.

The base editor was given that draft and told to keep the sentences, add the two facts, and remove other dollar amounts. The result does not contain "Vesper", "6.4", or "11". It is a different SaaStr answer about when to raise, with style distance 0.810. The voice score looks close because the new text is still a SaaStr answer. The facts were not repaired.

A plan that listed the two facts and banned every other dollar amount produced a pass-2 post about getting the first ten customers. "Vesper" and "6.4" are absent. Style distance is 0.975.

Requiring the first sentence to be exactly "Vesper Lane has $6.4 million ARR" produced a post that names Vesper Lane and then gives it about $40 million ARR, plus other amounts. The required sentence is not the opening. Style distance is 0.891.

The shorten instruction cut the founder X post from 523 characters to 134. The result starts mid-thought ("founder, though?") and is not a complete post. Character count alone is not a successful repair.

No repair both restored the supplied figures and kept the pass-2 draft.
