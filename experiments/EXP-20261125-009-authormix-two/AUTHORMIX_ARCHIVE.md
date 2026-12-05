# AuthorMix archive

`EXP-20261125-009` is a two-author adaptation. It is not a faithful negative reproduction of the ten-author paper.

Twain adapter `a637c77d037495d620059596f4e6c09ac49e004018be3658efba2415b6253408`. Austen adapter `b343ef1583147c450b5e9a5a270cd5f0662b1640b9484940a1faac14b81bae34`. Learned coefficients are in `metrics/mixing.pt`.

The mix adds effective low-rank updates. Signed coefficients are supported by the forward pass. Every learned coefficient stayed positive, from 0.442 to 0.672. The training loss was token likelihood. The paper's Toward-and-mutual-implication objective was not used. On four short paraphrases the learned mix style was 3.501 and the untouched base was 2.824. The ten-author experiment was not launched.
