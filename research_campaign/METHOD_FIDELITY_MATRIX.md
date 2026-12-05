# Method fidelity matrix

Thirty-four registry methods. Nineteen are workstation-owned and fifteen are teammate-owned. The four columns are separate. A yes in an earlier column does not imply a later one. No method has an independent validation. Teammate rows record the absence of an imported package. They are not new workstation results.

| Method | Owner | Implementation | Training | Generation improvement | Independent validation | Fidelity note |
| --- | --- | --- | --- | --- | --- | --- |
| M-DPO | workstation | yes | yes, 12 pairs, 24 steps | closer on the reused 24-title panel; later runs did not improve it | no | Authentic-article preference, not a style-only objective |
| M-CPE-RL | workstation | yes | yes, three short updates | no paired interval excludes zero | no | Prompted critic, not the released GRM |
| M-PREDICT-STEER | workstation | yes | yes, six steps, Lemkin only | no usable gain at 192 tokens | no | Wegmann and one layer replace STAR and the paper's layer sweep |
| M-PREDICT-LORA | workstation | yes | yes, gradient 3.53 | not shown | no | Logit change is not a generation result |
| M-CONTRAST-ABSTRACT | workstation | yes | vector only | no at the frozen λ 0.4 | no | Paraphrase replaces the model's own neutral text |
| M-PANZA | workstation | email path no; blog path yes | no new training | blog retrieval did not improve style | no | Not the email paper |
| M-PATEL | workstation | yes, linear head | yes, repeat fit | not a generation method | no | Not EncT5 or GPT-3 |
| M-MIRALLES | workstation | yes, as a score | no | not a generator | no | Neutralizer often fails |
| M-LIU-PEFT | workstation | yes | yes | no; farther than checkpoint 250 on short drafts | no | Regex mask, no LIMA merge |
| M-EDITORS | workstation | yes | yes | full-style interval versus random includes zero | no | Adapted subspaces |
| M-TINYSTYLER | workstation | yes | yes, 60 steps | author fine-tune farther than the official rewriter on six passages | no | Short-passage task |
| M-ASTRA | workstation | yes | yes | greedy drafts match SFT | no | Toward-only reward; full reward preferred fragments |
| M-RAFT | workstation | yes | yes | four-title style farther than checkpoint 250 | no | Not the production index |
| M-AUTHORMIX | workstation | yes, two authors | yes | learned mix farther than the base on four paraphrases | no | Not the ten-author paper |
| M-LONGFORM | workstation | yes, blog continuation | yes | 24-title style ties checkpoint 250; perspective farther | no | Not the paper's instruction corpus |
| M-STYLEADAPTED | workstation | yes | yes | full style moved away | no | Closed |
| M-STYLEVECTOR | workstation | yes | pairs, not a long train | no candidate advanced | no | Pairs also change content |
| M-KONEN | workstation | yes | vector only | collapsed at λ 1 | no | Smaller coefficients were not swept |
| M-DENSE | workstation | yes | no new training | style moved away | no | Retrieval control |
| M-RAGS-STYLE | teammate | workstation screen only | no | screen did not move full-article style closer | no | Not Flan-T5; not reimplemented |
| M-LIGHTRAG | teammate | separate Model F path | not this comparison | not crossed with checkpoint 250 | no | Teammate graph |
| M-APR | teammate | sample only | no | no adapter | no | Eight-row attribution sample |
| M-CHARACTERBOT | teammate | no | no | no | no | No package imported |
| M-CHARLORA | teammate | composition check | no | no adapter | no | Not a generation result |
| M-ZEROSTYLUS | teammate | no | no | no | no | No package imported |
| M-PERSONARAG | teammate | no | no | no | no | A local rerank is a different system |
| M-ONTOLOGY | teammate | contracts only | no | no admitted documents | no | Not a generator |
| M-CHEN-PROMPT | teammate | no | no | no | no | Blocked on missing paper figures |
| M-ELICIT | teammate | no | no | no | no | No package imported |
| M-LOGIC | teammate | no | no | no | no | No package imported |
| M-PERFINE | teammate | no | no | no | no | No package imported |
| M-PPLUG | teammate | no | no | no | no | Colab handoff only |
| M-GLASS | teammate | no | no | no | no | Colab handoff only |
| M-DSPA | teammate | no | no | no | no | Colab handoff only |

Checkpoint 250 remains the selected full-article generator. The 12-pair DPO row is the only workstation method with a full-article paired improvement on style and perspective, and that improvement is not independently validated.
