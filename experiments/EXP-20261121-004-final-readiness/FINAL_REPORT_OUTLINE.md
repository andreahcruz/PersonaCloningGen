# Final report outline

This outline is new material for the course write-up. It does not replace `docs/final_report_support/13_final_report_outline.md` or the submitted first-semester report. Citations already in those files stay as written. No new paper is cited here except the StyleVector paper already named by `EXP-20261120-003` (Zhang et al., arXiv:2503.05213).

`docs/final_report_support/10_rubric_compliance_matrix.md` is the rubric paraphrase used here. It does not award a grade. The largest recorded gaps are the 4-point web demo and workbook 6.3 / Appendix A.

## 1. Question

Can a train-only QLoRA adapter make Llama 3.1 8B Instruct write closer to Jason Lemkin on the existing style and perspective distances, and did any later method beat that adapter under the frozen 0.05 rule?

## 2. Architecture that was actually run

- Generator: checkpoint 250, retrieval off, one-line blog prompt, temperature 0.7, top-p 0.9, repetition penalty 1.15.
- October cap 768 for the benchmark and the demo default. Production cap 2008 only when selected. The frozen test file already stores 2008 and has not been run.
- Optional and off by default: persona block, format specification, dense `lemkin_train_only` (21,193), LightRAG partial graph (2,713 of 13,140 eligible).
- Legacy Ollama path remains in the API and currently fails closed because collection `lemkin_content` is absent.
- Distinguish proposal from execution wherever an older report describes LightRAG-on-checkpoint-250 or a deployed web app as finished. Official Model F is F-REL, not this demo.

## 3. Training

Multitask QLoRA, rank 16, 250 steps, executed mixture in `EXP-20261111-010`. Validation loss 2.704 at step 250. Later blog-only, three-epoch, and generic social runs are comparisons, not the selected weights.

## 4. Data and provenance

Train-only split `experiments/EXP-20261001-008-repaired-balanced-split/raw/split_assignments.jsonl`, SHA-256 `1e3ae21d2dd857c097b8d6816bb0941376d3f6719d142bd0f78a8c1848a8b3f6`. The 30-topic gold file is a comparison benchmark, not an untouched final test. The untouched test is the 16+16 file audited in this experiment.

## 5. Comparison tables

Use the master summary. Required rows: base model, checkpoint 250, blog-only step 215, three-epoch step 429, expanded social, dense notes, retrieval-conditioned arms, prompt arms, title-frame reverse instruction, StyleVector on the base model and on checkpoint 250. Put sample size and interval beside every difference.

## 6. Main quantitative findings

Retrieval-off checkpoint 250 had the best October style in the 312-draft crossover (screening 0.692, confirmation 0.723). Dense notes made every adapter in that matrix worse. Three-epoch step 429 was style +0.013 [−0.065, 0.102] versus checkpoint 250. StyleVector improved the base model and did not clear a confirmation on checkpoint 250.

## 7. Negative results

State each negative result as “no demonstrated improvement on this comparison.” Separate the title-derived reverse instruction from content-derived reverse instructions. Separate blocked CharacterBot and TinyStyler data construction from completed training.

## 8. Limitations and threats

Generic social prompts, repeated documents, one index and one note budget, partial LightRAG graph, small StyleVector screen, development panels that are not the frozen test, and a graphical browser session that did not commit a topic. The test has not been scored, so the report must not treat validation rankings as a final-test result.

## 9. Reproducibility

Point at `SELECTED_MODEL_MANIFEST.md` and the hash check. Name the two Python environments: training 3.11.9 and unit-test 3.10. Record that FastAPI and Streamlit were loaded from an external target so the training environment’s NumPy and torch were not replaced.

## 10. Future work

Authorized final-test generation. A human-audited perspective key. Content-derived reverse instructions. A content-preserving style-transfer file. A decision to finish or stop the LightRAG backlog. Course slides, screenshots, and a runtime target. None of these is a reason to start training on the current blocked files.
