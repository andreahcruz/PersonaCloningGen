# Inference-control experiment

Experiment: EXP-20261112-002-inference-control.
Frozen control sha256: d1b58239a5e035fd687fada8ca998a0f433cbc47ca1b1c2332ec4499f6025b24.
Checkpoint 250 sha256: 11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed.
Historical relabel sha256: 850e9aa88d04fa4e7c9490d5d974715c8a1018c47c7ada340d642b4b2afea530.
Writing quality was not scored.
New responses: 18. Generation seconds summed across cells: 349.0.
Peak observed GPU used MiB: 8521.0.

## Decision

B. The larger budget produced a sentence-final ending on the clipped article, and it did not bring that article into the requested length.

## Multi-task cells

- v1 blog_article-01: words 1362 -> 1111 (distance 262 -> 11), stop length -> eos, sentence-final False -> False, style 0.5956 -> 0.4748 (-0.1208), task 1.0, echo False, repeat 0.015343.
- v1 blog_article-05: words 1064 -> 678 (distance 0 -> 0), stop eos -> eos, sentence-final True -> True, style 0.6007 -> 0.5682 (-0.0325), task 1.0, echo False, repeat 0.001481.
- v1 blog_opening-01: words 214 -> 172 (distance 34 -> 0), stop eos -> eos, sentence-final False -> True, style 0.8571 -> 0.9139 (0.0568), task 0.5909, echo False, repeat 0.0.
- v1 x-01: words 52 -> 28 (distance 0 -> 0), stop eos -> eos, sentence-final True -> True, style 0.7965 -> 0.7899 (-0.0066), task 0.5, echo False, repeat 0.0.
- v2 blog_article-01: words 1362 -> 1637 (distance 262 -> 537), stop length -> eos, sentence-final False -> True, style 0.5956 -> 0.6142 (0.0186), task 0.5, echo False, repeat 0.037944.
- v2 blog_article-05: words 1064 -> 1064 (distance 0 -> 0), stop eos -> eos, sentence-final True -> True, style 0.6007 -> 0.6007 (0.0), task 0.9285, echo False, repeat 0.01131.

## Other arms

- v1 base blog_article-01: words 559 -> 489, stop eos -> eos, sentence-final True, style 1.9255 -> 1.301.
- v1 relabel blog_article-01: words 385 -> 328, stop eos -> eos, sentence-final True, style 0.5618 -> 0.6409.
- v1 base blog_article-05: words 431 -> 522, stop eos -> eos, sentence-final True, style 1.2273 -> 1.4788.
- v1 relabel blog_article-05: words 268 -> 260, stop eos -> eos, sentence-final True, style 0.7139 -> 0.7493.
- v1 base blog_opening-01: words 126 -> 139, stop eos -> eos, sentence-final True, style 1.5712 -> 1.7391.
- v1 relabel blog_opening-01: words 272 -> 290, stop eos -> length, sentence-final False, style 0.8824 -> 0.8473.
- v1 base x-01: words 59 -> 48, stop eos -> eos, sentence-final False, style 0.6648 -> 0.6966.
- v1 relabel x-01: words 10 -> 34, stop eos -> eos, sentence-final True, style 0.7786 -> 0.7389.
- v2 base blog_article-01: words 559 -> 559, stop eos -> eos, sentence-final True, style 1.9255 -> 1.9255.
- v2 relabel blog_article-01: words 385 -> 385, stop eos -> eos, sentence-final True, style 0.5618 -> 0.5618.
- v2 base blog_article-05: words 431 -> 431, stop eos -> eos, sentence-final False, style 1.2273 -> 1.2273.
- v2 relabel blog_article-05: words 268 -> 268, stop eos -> eos, sentence-final True, style 0.7139 -> 0.7139.

The X family is one repeated prompt, reported once. No fine-tune was started.
