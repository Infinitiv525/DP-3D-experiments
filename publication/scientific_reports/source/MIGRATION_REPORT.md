# Scientific Reports migration report

## Completed

The article was migrated into the supplied Springer Nature template, using
`sn-jnl.cls` and the Nature numerical bibliography style. The main manuscript
and Supplementary Information each have one complete `.tex` file. The supplied
`sn-article.tex` example and the original IEEE manuscript were preserved.

The main structure is Introduction, Results, Discussion, and Methods.
Background was retained in the Introduction; limitations and the concluding
interpretation were retained in Discussion. Data availability and Code
availability are explicit statements. Author order is unchanged, with Nikola
Tomaščíková as corresponding author. Department affiliations follow the
existing verified metadata. The submitting author supplied contribution
descriptions and confirmed no competing interests for all authors.

The project acknowledgement and the existing short AI-assistance disclosure
were retained. The name OpenAI Codex appears only in Acknowledgements.
Methods also identifies AI-assisted software preparation generically and
cross-references that disclosure. IEEE publication metadata and biographies
were removed from the new manuscript.

## Journal-format checks

The current [journal guidelines](https://www.nature.com/srep/author-instructions/submission-guidelines)
were consulted. The title contains 17 words; the unstructured abstract has
174 words. The main text, excluding Methods and display items, is
approximately 2,609 whitespace-delimited words. There are six keywords,
28 references, five main figures, and three main tables. Supplementary
Information contains supplementary methods, three figures, and two tables.
Tables remain editable LaTeX. The main PDF is below the 3 MB initial-submission
limit. Its 19 single-column author-template pages are not a prediction of the
publisher's final typeset page count.

## Display-item mapping

| Original label/file | New location |
|---|---|
| Workflow / `fig0_workflow.png` | Main Figure 1 |
| Accuracy / `tab:accuracy` | Main Table 1 |
| Primary contrasts / `tab:contrasts` | Main Table 2 |
| Paired effects / `fig2_primary_contrasts.png` | Main Figure 2 |
| Search behavior / `tab:behavior` | Main Table 3 |
| Search trajectories / `fig4_search_trajectories.png` | Main Figure 3 |
| Training diagnostics / `fig6_training_diagnostics.png` | Main Figure 4 |
| Flow field / `fig8_final_flow_case.png` | Main Figure 5 |
| Configurator settings / `tab:configurators` | Supplementary Table S1 |
| Rationale audit / `tab:rationale` | Supplementary Table S2 |
| Accuracy plot / `fig1_test_accuracy.png` | Supplementary Figure S1 |
| Search cost / `fig3_search_cost.png` | Supplementary Figure S2 |
| Latency / `fig5_latency.png` | Supplementary Figure S3 |

## Integrity and compilation checks

`python check_migration.py` passes: the original article hash is unchanged,
the new `.bib` is byte-identical to the existing one, all 28 citation keys
are retained, all 13 display items are accounted for, all eight images have
unchanged SHA-256 hashes, and the numerical table cells match for all five
tables. No experiment was rerun and no inferential result was changed.

Both PDFs compile without LaTeX errors, unresolved citations or references,
or overfull boxes. The publisher template emits underfull spacing diagnostics;
the rendered pages were checked for clipping, overlapping text, and table
legibility. The final main PDF has 19 pages; Supplementary Information has
5 pages. Both documents also compiled from a separate extraction of the
portable source package, independently of the original manuscript folders.

The supplied `bst/sn-nature.bst` has a stack-underflow bug for conference
entries without an editor. The manuscript's local copy `sn-nature.bst` was
fixed to return the recorded conference name safely; it also renders
conference-paper titles in roman type. The original supplied style remains
unchanged under `bst/`. Bibliographic records were not edited.

## Scope of readiness

The migration prepares files for author review and journal submission. Final
coauthor approval and the journal cover letter remain author actions. The
existing limitation on end-to-end reproducibility was retained: all executed
sources identified in the archive manifest must be restored and verified
before complete rerun support is claimed. The existing public release still
contains the earlier journal-format manuscript; no new upload or submission
was performed by this migration.
