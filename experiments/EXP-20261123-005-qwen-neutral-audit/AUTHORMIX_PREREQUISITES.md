# AuthorMix prerequisites

Source: local file `research_campaign/papers/authormix-2603.23069.pdf`. Section 3 has three steps.

1. Train one LoRA per high-resource author. The paper uses 10 Project Gutenberg authors from Liu et al. (2024b), each with more than 2,000 texts, via the Gerlach and Font-Clos (2018) corpus. Section 4.1 keeps those 10 disjoint from 10 target authors and 10 source authors.
2. For a new target, learn mixing weights over the frozen author LoRAs. The mix is layer-wise. The coefficient may be negative, so an adapter can be suppressed at a layer. The base model and the LoRA weights stay frozen. Only the mixing matrix is updated. The reward is the geometric mean of the Patel et al. Toward style score and the Babakov et al. mutual-implication score. The paper also reports a LoRAHub search and a GRPO variant.
3. At inference, the mixed model rewrites a source text. Target examples are not required at inference.

Section 3.1 builds each author adapter from pseudo-parallel pairs. An LLM paraphrases the author's text into a neutral version that removes vocabulary, rhythm, and syntax while keeping the meaning. The LoRA is trained to reconstruct the original from that paraphrase. The paper reports Away 0.91, Toward 0.01, MIS 0.79, and CoLA 0.89 for that paraphrase check.

## What this corpus does not supply

One extra contemporary author does not match the setup. The source adapters are ten literary authors, not a second SaaS blogger added to Jason Lemkin. Guest-founder posts stay out of the Lemkin author corpus. Project Gutenberg texts of that period are public-domain literary works, and the Liu et al. author list and split were not downloaded. A download is not useful until the paraphrase step exists.

The paraphrase step is the same kind of meaning-preserving neutralization that failed for EDITORS and TinyStyler. The mixing reward also needs the Patel style score and the Babakov mutual-implication model. Neither is a local dependency of this experiment. No AuthorMix adapter was trained.
