# Method status

The registry file has 34 entries. Status numbers: 1 not started, 2 prerequisites, 5 pilot, 7 blocked, 8 archived. None is 3, 4, or 6. Teammate ownership follows `research_campaign/workstation_runs/BLOCKERS.md`.

| Method | Owner | Status | What was run | Faithfulness | Result | Blocker | Artifact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M-EDITORS | workstation | 8 archived | Scaled training and 24-title ablation | Adapted subspaces | EDITORS minus random full style includes zero | Archived | `EXP-20261123-009` |
| M-DPO | workstation | 5 exploratory | 12-pair, checkpoint-rejection, 32-pair | Authentic-article pairs, not a style-only preference | 12-pair closer on the reused panel; later runs did not improve it | No untouched confirmation panel | `bb8f1530076d82638ee982002c0dc941b5c8e35ba4273adddecd9b108daec025` |
| M-TINYSTYLER | workstation | 5 | Official inference and a 60-step author fine-tune | Author fine-tune is an adaptation | Fine-tune style 2.555 versus official 1.634 on six short passages | Not a title pipeline | `eec0e0bb9d377be908d997f3672585a660d3d8d322c90f1df283799152cdd127` |
| M-ASTRA | workstation | 5 adapted | SFT then reward-ranked DPO | Wegmann embeddings and a toward-only reward | DPO weights moved; 16 greedy outputs match SFT | LUAR is not local | SFT `16ef5168…`, DPO `98eafe63…` |
| M-RAFT | workstation | 5 | Sentence oracle pilot and four-title screen | Source-isolated notes, not the production pipeline | Four-title style 1.322 versus checkpoint 250 at 0.604 | Do not integrate | `0d66046113275770636ac81d5636238d8dd314dcb1d4e0520def1d45e9cc721a` |
| M-AUTHORMIX | workstation | 5 adapted | Two GITenberg adapters and signed mixing | Two authors and token likelihood, not ten authors or Toward×MIS | Learned mix style 3.501 versus base 2.824 on four short paraphrases | Ten-author reward not run | Twain `a637c77d…`, Austen `b343ef15…` |
| M-CPE-RL | workstation | 5 adapted | Four-title screen of the three saved adapters | Prompted critic, default off-policy ratio `exp(log π)` | Style 0.678, 0.643, and 0.653 versus checkpoint 250 at 0.566 | Released 14B GRM was not loaded | Hybrid `670641bd…` |
| M-LONGFORM | workstation | 5 | Reverse-instruction continuation and title plans | Adapted, not the paper's instruction corpus | Neither continuation passed | Archived | `EXP-20261122-005`, `EXP-20261122-007` |
| M-STYLEADAPTED | workstation | 5 | Identifier training and an inference-name check | Base-then-instruct application | Full style moved away from checkpoint 250 | Archived | `EXP-20261122-008`, `EXP-20261123-001` |
| M-STYLEVECTOR | workstation | 5 | 21 pairs and four candidates | Pairs also change content | No candidate advanced | Content is not held fixed | `EXP-20261120-003` |
| M-KONEN | workstation | 5 negative | Lambda 1.0 at layers 18–20 | Equation 5 at one coefficient | Text collapsed; style moved away | A smaller coefficient was not swept | `EXP-20261122-003` |
| M-DENSE | workstation | 5 negative | Train-only dense context | Retrieval control | Style moved away; claim support was high | Not a style method | `EXP-20261114-004` |
| M-PANZA | workstation | 7 blocked | Blog reverse-instruction runs exist and are not this method | Email RAG plus PEFT on a personal email archive | None for the email mechanism | No local email archive, and the Enron sets were not downloaded | none |
| M-LIU-PEFT | workstation | 5 adapted | Name-masked next-token LoRA and a matched ordinary LoRA | Person-name labels set to −100; spaCy and LIMA were not used | 128-token style 2.728 versus 2.726; checkpoint 250 is 1.062 | Appendix C's numeric schedule was not in the text extract | Masked `13dfb5d3…`, ordinary `45a40d43…` |
| M-PATEL | workstation | 5 adapted | Six prompted attributes and an MSE linear head | Local Llama replaces GPT-3; a linear head replaces EncT5 | The head moved and the three prompts differed | STYLEGENOME and EncT5 were not used | `EXP-20261125-013` |
| M-MIRALLES | workstation | 5 measured | OSST and nOSST-ZS on three pairs | Mean token log probability of the styled text | nOSST-ZS −0.012 same author, −0.715 cross author, +0.105 paraphrase | Neutral rewrites were imperfect; this is not a generator | `EXP-20261125-014` |
| M-PREDICT-STEER | workstation | 5 adapted | Six-step predictor from a Wegmann author vector | End-to-end token loss; STAR was not used | Gradient 6.75; cosine with the manual vector −0.011; short style 2.803 versus 4.062 | One layer and one draft | `EXP-20261125-015` |
| M-PREDICT-LORA | workstation | 5 adapted | Rank-4 q/v hypernetwork at layer 16, plus a direct LoRA | Predicts the low-rank factors, not a mixture | Gradient 3.53; direct greedy draft matched the base | Not the paper's layer subset | Direct `70b8a86a…` |
| M-CONTRAST-ABSTRACT | workstation | 5 adapted | Author residual minus paraphrase residual | PEGASUS paraphrase stands in for the model's own neutral abstract | Matched steering at full strength emitted an empty draft | Lambda was not swept | `EXP-20261125-015` |
| M-APR | teammate | 2 in JSON; the markdown records an 8-row sample | English paraphrase sample, no adapter | Attribution sample only | HappyFox row keeps another speaker | Teammate data preparation | `EXP-20261122-006` |
| M-CHARACTERBOT | teammate | 2 | None | Not tested | None | Speaker-checked essays are not handed off | none |
| M-CHARLORA | teammate | 2 | Composition check only | Not trained | No adapter | Teammate data preparation | `research_campaign/code/charlora.py` |
| M-ZEROSTYLUS | teammate | 2 | None | Not tested | None | Teammate templates | none |
| M-PERSONARAG | teammate | 1 | A different local rerank exists | Not the paper | Not scored as PersonaRAG | Teammate | `persona_pipeline` |
| M-RAGS-STYLE | teammate | 5 | BM25 versus one Wegmann neighbor | Not Flan-T5 | Neither moved full-draft style closer | Teammate method; workstation screen only | `EXP-20261122-001` |
| M-LIGHTRAG | teammate | 5 | F-REL on the October relabel adapter | Separate system | Not crossed with checkpoint 250 | Teammate graph | Model F |
| M-ONTOLOGY | teammate | 2 | ONT-01 contracts | Not retrieval | Zero admitted documents | Teammate extraction | `EXP-20261108-004` |
| M-CHEN-PROMPT | teammate | 7 | None | Not tested | None | Teammate prompts | none |
| M-ELICIT | teammate | 2 | None | Not tested | None | Teammate prompts | none |
| M-LOGIC | teammate | 7 | None | Not tested | None | Teammate planning | none |
| M-PERFINE | teammate | 7 | None | Not tested | None | Teammate profiles | none |
| M-PPLUG | teammate Colab | 2 | None | Not tested | None | Colab handoff | none |
| M-GLASS | teammate Colab | 7 | None | Not tested | None | Colab handoff | none |
| M-DSPA | teammate Colab | 7 | None | Not tested | None | Colab handoff | none |

The six previously untested workstation methods now have bounded runs in `EXP-20261125-012` through `EXP-20261125-015`. Panza remains blocked on an email archive. Checkpoint 250 stays selected. The 12-pair DPO adapter stays an unconfirmed exploratory candidate. No new adapter is promoted.
