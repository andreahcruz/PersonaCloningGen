# Local paper review coverage

Checked 2026-11-19 against `docs/research/manifest.csv`, `docs/research/INDEX.md`, and `docs/research/papers/`.

## Inventory counts

Verified by counting files and manifest rows.

| Item | Count | Source |
| --- | ---: | --- |
| Files in `docs/research/papers/` | 119 PDFs | directory listing |
| Manifest rows | 126 | `docs/research/manifest.csv` |
| `PRIMARY_RESEARCH_CANDIDATE` | 119 | same |
| `DERIVED_RESEARCH` | 3 | same |
| `PROJECT_EVIDENCE` | 2 | same |
| `HISTORICAL_PROJECT_MATERIAL` | 2 | same |
| Primary papers `TEXT_EXTRACTED_NOT_SYNTHESIZED` | 111 | status column |
| Primary papers `SELECTIVE_CONTENT_REVIEW` | 8 | status column |

`docs/research/INDEX.md` (audit date 2026-10-03) states the same 119 / 126 split and says the remaining 111 candidates were extracted, not claim-reviewed. That statement is still true. Eight primary PDFs have selective review status in the manifest: Wang 2025 implicit style, Dettmers QLoRA, Liu 2024 style PEFT, Zerhoudi PersonaRAG, Chen 2024 style prompts, Neelakanteswara RAGs to Style, Ramu StyleAdaptedLM, and Liu 2023 narcissistic evaluators.

`docs/research_audit/RESEARCH_EVIDENCE_MATRIX.csv` later read a decision subset, including CharacterBot, ASTRAPOP, Llama 3, InstructGPT, Lost in the Middle, RAFT, Hu and Collier, Li long-context, PILOT, and LightRAG. Several of those rows are still `TEXT_EXTRACTED_NOT_SYNTHESIZED` in the manifest. The matrix is a review artifact. It did not update the inventory status.

This pass opened the first pages, and venue lines where present, of TinyStyler, StyleVector, Jangra, Konen, Liu style PEFT, CharacterBot, StyleAdaptedLM, RAFT, RAGs to Style, and ASTRAPOP. It also scanned every paper's first page for the strings Panza, GLASS, eliciting, and StyleVector. That is not a claim that 119 papers were read.

## Filename and identity problems already on record

`INDEX.md` records duplicate filename numbers, two identical GraphRAG byte hashes under different names, and two files whose titles are not the papers the filenames name. The matrix marks them as negative evidence:

- `[006] Shao 2024 - Authorship Style Transfer ITDA.pdf` extracts as Huang, topological superconductivity.
- `[026] Przystalski 2026 - Stylometry Human vs LLM Texts.pdf` extracts as a ventilator-pressure paper.

`[005] Li 2025 - Beyond Profile Deep Persona Simulation.pdf` is CharacterBot. The PDF authors are Zixiao Wang, Duzhen Zhang, Ishita Agrawal, Shen Gao, Le Song, and Xiuying Chen. The filename's "Li" is wrong. Local copy: arXiv:2502.12988v3, 24 Jul 2025.

## Papers named in the request, local status

| Requested work | Local file | What this pass verified in the PDF |
| --- | --- | --- |
| CharacterBot / Beyond Profile | `[005]`, authors Wang et al., not Li | arXiv:2502.12988v3, 24 Jul 2025. Method on page 1 matches the matrix. |
| Customizing LLM style with PEFT | `[039]` Liu, Diddee, Ippolito | Title and author-memorization abstract match. |
| RAFT | `[091]` Zhang et al. | First page says "Preprint, Under Review." Domain QA, not author style. |
| TinyStyler | `[082]` Horvitz et al. | arXiv:2406.15586v2, 7 Nov 2024. Few-shot rewrite with authorship embeddings, 800M model. |
| StyleVector | `[064]` Zhang et al. | arXiv:2503.05213v1, 7 Mar 2025. Training-free activation steering. Abstract states an 8% relative personalized-generation gain and 1700× less storage than PEFT. |
| Evaluating style-personalized generation | `[063]` Jangra et al. | arXiv:2508.06374v2, 14 Oct 2025. The string "2026" does not occur. The local PDF does not support calling it EMNLP 2026. |
| Style vectors (Konen) | `[061]` | Activation addition from recorded hidden states. Different paper from StyleVector. |
| Panza (2026) | absent | First-page scan of all 119 PDFs found no Panza. No table is quoted. |
| GLASS, EMNLP 2026 | absent as that paper | "glass" hits are ordinary words in other PDFs. No GLASS method is quoted. |
| Interpreting style via style-eliciting prompts (2026) | absent | No first page contains that title. "Eliciting" hits Kojima's zero-shot reasoners paper, which is a different work. |

## What "reviewed" means in the matrix below

- **Opened this pass:** title page and, where noted, venue string read from the local PDF with `pypdf`.
- **Prior matrix, not re-read end to end:** claims stay attributed to `docs/research_audit/RESEARCH_EVIDENCE_MATRIX.csv` and are not upgraded to a full re-review.
- **Not in library:** method name only. No numbers.

The October index's warning stands. Extraction is not a literature review.
