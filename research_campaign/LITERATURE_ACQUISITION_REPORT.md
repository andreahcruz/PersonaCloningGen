# Literature acquisition

Checked 2026-11-22. PDFs are stored in `research_campaign/papers/`. SHA-256 is of the downloaded file. No third-party repository was executed. GLASS, LOGIC, and PerFine were not replaced with nearby papers.

## Obtained

| File | Source | SHA-256 |
|---|---|---|
| `rags-to-style-2024.personalize-1.11.pdf` | https://aclanthology.org/2024.personalize-1.11/ | `d1369aaef1ab6072a23375190e76af5fb9a18e8dc4808e6fe0d4ba4eac084edb` |
| `longform-2024.findings-emnlp.414.pdf` | https://aclanthology.org/2024.findings-emnlp.414/ | `c409dd96b54a6b0b053d9c307c87e7615a529ec315d1d762b3c4a6639037f6ae` |
| `panza-nicolicioiu26a.pdf` | https://raw.githubusercontent.com/mlresearch/v328/main/assets/nicolicioiu26a/nicolicioiu26a.pdf | `578171e1d98599278fad5211342dfd6802c65a7df704827c71d650df55ee72f1` |
| `konen-2024.findings-eacl.52.pdf` | https://aclanthology.org/2024.findings-eacl.52/ | `535cfea4beaf34bf0b860367044224f1f5cb5d08659017b743f2b7f85fc98823` |
| `stylevector-2025.acl-long.353.pdf` | https://aclanthology.org/2025.acl-long.353/ | `00dae6a5594f968964df6ac8fde9166dd4319e84a8f9f74d9d5dc75c66b2fb49` |
| `wegmann-2022.repl4nlp-1.26.pdf` | ACL 2022.repl4nlp-1.26, the paper named by the Style-Embedding card | `5555755f0e47c7f222aa12d1b6faf9115383f82f0ce96b5feede8c3d71d9a396` |
| `editors-2611.20846.pdf` | https://arxiv.org/abs/2611.20846v2 | `6ce10e8507bdf0e6ddc2f9bfc1941cb586a0baf8104f5df1c492103b79a8f99e` |
| `authormix-2603.23069.pdf` | https://arxiv.org/abs/2603.23069v4 | `6fec0bc1e047eb4eef24fe93f31618dfc65952ff360795a363938b85f65933a1` |
| `dspa-2603.21461.pdf` | https://arxiv.org/abs/2603.21461v2 | `bdd2942226b3a4d0791584a8ff1e48defdaef4b1090efb0a7dede63bb1bee25a` |
| `eliciting-2606.05716.pdf` | https://arxiv.org/abs/2606.05716v1 | `6a1aa175c75f5d964c5732da4cde4582c5fadb652b5395cb3d57781e8789107c` |
| `critique-post-edit-2510.18849.pdf` | https://arxiv.org/abs/2510.18849v1 | `8c38d05b5b029d2734cc89ac030f2d69a6613700efafda1f533605a3afeec692` |
| `wnut-2026.wnut-1.17.pdf` | https://aclanthology.org/2026.wnut-1.17/ | `2d361cb589e77176feef09f04afb8e4f205ab31da02387addeb999a9c61d40bd` |
| `predict-steering-2610.03163.pdf` | https://arxiv.org/abs/2610.03163v1 | `fce2f9622c818d8f6bf85fbb690c41e5f2aaa137901df15e648b49dd87a25e84` |

The WNUT PDF and the arXiv PDF are the same paper, Popp, Liu, Sinhamahapatra, and Niehues, “Predicting Steering Vectors and Adapter Weights for Few-Shot Author-Style Transfer.” The hashes differ because the files are the proceedings copy and the preprint. It was not in the 31-row registry.

Panza’s PMLR HTML page is `panza.html`, SHA-256 `6b5c09610a383752cb3ca3eff44fe07576501ded1ff5f3cf73edf0bface4ed61`. The citation is Nicolicioiu et al., CPAL 2026, PMLR volume 328.

## Not obtained

| Name | Search | What came back | Status |
|---|---|---|---|
| GLASS | arXiv API query `GLASS` | Stained Glass Transform, glass-ceiling networks, glass-box models, AR glasses. No text-style steering paper with that name. | Accessibility failure. Not registered as an implementation. |
| LOGIC | arXiv API query `LOGIC` | Logic-programming and quantum-logic titles. No generation-planning method with that name. | Accessibility failure. |
| PerFine | arXiv API query `PerFine` | One unrelated hit, “Iterative Critique-Refine Framework for Enhancing LLM Personalization,” arXiv:2510.24469v2. That title is not PerFine and was not downloaded as a substitute. | Accessibility failure. |

## Method records from the obtained papers

| Method | Original model | Data and objective | Inference operation |
|---|---|---|---|
| RAGs to Style | Wegmann style embeddings, then Flan-T5. AdamW, learning rate 5e-5, 20 epochs, max length 512, beam size 4. | LaMP-7 tweets and LaMP-4 news titles. Rank a user’s documents by cosine similarity to the mean style embedding and condition the generator on the top documents. | This wave runs only the ranking step on checkpoint 250. Flan-T5 training was not run. |
| LongForm | Instruction-tuned LMs. The dataset paper’s procedure is reverse instructions, not a title paraphrase. | Human documents from C4 and Wikipedia. An LLM writes an instruction that should regenerate the document. Train with those pairs. | Not run. The earlier title-restatement experiment is not this method. |
| Panza | Llama-3-8B or Phi-3-Mini. LoRA and RoSA. Next-token loss on (instruction, email) pairs. | A user’s own email archive. Optional training-time RAG from cosine similarity in a smaller model’s embedding space. | Not run. Needs a lawful email archive, which this blog corpus is not. |
| Konen | Alpaca-7B / LLaMA-7B. Layers 18, 19, and 20. Lambda grid 0 to 4. | Yelp sentiment, GoEmotions, Shakespeare versus modern. Eq. 5: mean last-token activation of class s minus the mean of the other classes. | Bounded pilot in `EXP-20261122-003`. The official repository was read and not executed. |
| StyleVector | LLaMA-2-7B-chat, greedy, GPT-3.5 neutral writer. Mean last-token difference, unnormalized, added on generated tokens. | LaMP and LongLaMP. | Already screened in `EXP-20261120-003`. Audited, not rerun. |
| EDITORS | Diagnostic LoRA on style-neutral statements, then a style LoRA trained with activation deflation away from the content subspace. | Authorship-attribution and style-imitation corpora. | Not run. Needs the style-neutral statement pipeline. |
| AuthorMix | Per-author LoRAs on high-resource Gutenberg authors, then layer-wise mixing weights optimized by a joint style-and-meaning score. | Project Gutenberg. One target author needs only a handful of texts, but the mixture starts from several source adapters. | Not run. One author cannot supply the source mixture. |
| DSPA | Gemma-2-2B/9B and Qwen3-8B with sparse autoencoders. No base-model weight update. | Preference triples. A conditional map from prompt SAE features to generation SAE features. At decode time, only token-active latents change. | Not run. No SAE for Llama 3.1 8B is in this repository. Identity is the exact title match above. |
| Style-eliciting prompts | A decoder trained on synthetic text from 1,010 style features. The decoder emits a natural-language style prompt. | The prompt then steers an LLM. | Not run. The decoder and the feature inventory are not local. |
| Critique-Post-Edit | Qwen2.5-7B and 14B. A generative reward model writes scores and critiques. The policy revises its own output and is trained with that signal. About 18k annotated samples. | Personalization benchmarks, length-controlled. | Not run. Needs the reward-model annotations and an RL step. |
| Predicting steering vectors and LoRA adapters | A shared MLP reads an author embedding. One head emits a steering vector. One head emits LoRA weights. A contrastive steering baseline contrasts an author’s abstracts with style-neutral generations of the same content. | arXiv cs.AI and cs.LG abstracts through 2022, 328 authors, three examples and one held-out abstract. | Not run. Registered as three new methods because the paper was absent. |

Chen and Moscholios, arXiv:2410.03848v1, was already local. Its prompt strings are not in the PDF text, the HTML, or the arXiv source tarball. See `CHEN_PROMPT_REPLICATION.md`.
