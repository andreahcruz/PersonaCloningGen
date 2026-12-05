# Report figure and table index

All independent numbers come from EXP-20261203-001. Historical figures are the earlier recovered charts and are labeled that way. SVG is the source. PNG copies exist for the two charts that matplotlib redrew.

| Item | File | Evidence class |
| --- | --- | --- |
| 1. Model lineage | `figures/model_lineage.svg` | Historical lineage, checked against `MODEL_LINEAGE_GRAPH.json` |
| 2. Training rows | `figures/training_rows.svg` | Development training records |
| 3. Supervised tokens | `figures/supervised_tokens.svg` | Development training records |
| 4. Schedule comparison | `figures/schedule_comparison.svg` | Development curriculum |
| 5. Checkpoint screen, blog style | `figures/development_screen_blog_style.svg` | Development, n=2 |
| 6. Compute seconds | `figures/compute_seconds.svg` | Development wall clock |
| 7. Independent joint success by medium | `figures/independent_model_by_medium.svg` and `.png` | Independent, n=30 |
| 8. X paired contingency | `figures/independent_x_contingency.svg` and `.png` | Independent, n=30 |
| 9. All-draft style by medium | `figures/independent_blog_style.svg` | Independent. The title covers all three mediums. Lower is closer. |
| 10. Architecture availability | `figures/retrieval_availability.svg` | Independent cell ledger |
| 11. Dense interaction | `figures/dense_interaction.svg` | Exploratory paired subset |
| 12. Development versus independent X | `figures/development_vs_independent.svg` | Two panels, not pooled |
| 13. Proposed route | `figures/final_route.svg` | Not installed |
| Cell ledger | `INDEPENDENT_CELL_RECONCILIATION.csv` | 540 planned, 495 valid, 45 missing retrieval |
| Mechanical scores | `INDEPENDENT_MECHANICAL_RESULTS.csv` | 495 rows, completion-assessment.v2 |
| Topic codes | `INDEPENDENT_SEMANTIC_ASSESSMENTS.csv` | Agent-assisted |
| Quality codes | `INDEPENDENT_WRITING_QUALITY_ASSESSMENTS.csv` | Agent-assisted; perspective indeterminate |
| Paired tests | `PAIRED_STATISTICAL_COMPARISONS.csv` | Six joint tests marked primary |
| Model table | `INDEPENDENT_MODEL_COMPARISON.md` | Independent |
| Architecture table | `INDEPENDENT_ARCHITECTURE_COMPARISON.md` | Independent, small n |
| Retrieval | `RETRIEVAL_AVAILABILITY_REPORT.md` | Independent |
| Prompt comparison | `DEVELOPMENT_VS_INDEPENDENT_ANALYSIS.md` | Cross-panel |
| Findings | `FINAL_RESEARCH_FINDINGS.md` | Claims separated by evidence class |
| Limitations | `FINAL_SYSTEM_LIMITATIONS.md` | Includes the earlier development limits |

Context-conditioning coverage is the retrieval figure, not a claim that every training row contained context. The original-versus-interleaved schedule is `schedule_comparison.svg`. The DPO comparison that selected step 735 is development evidence in DEC-046 through DEC-048, not a new independent chart.

Copies of the figures also sit in `research_dashboard/figures/` after the dashboard rebuild.
