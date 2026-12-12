# Minimal Scientific Reports adaptation: validation record

The authoritative content source is the approved IEEE manuscript
`../ACCESS_latex_template_20260513/article.tex`, SHA-256
`fadd1576bdd71db5ff013d7cb74d763e06d9c4b1b7890b8021b5834d7f0a5d1f`.

## Restored exactly

- The complete 197-word abstract, full title, and keywords.
- All approved scientific paragraphs from Introduction through Conclusion,
  including all section titles and their original order.
- Separate Background, Materials and Methods before Results, Evaluation
  and Statistical Analysis, Limitations, Reproducibility and Data
  Availability, and Conclusion.
- Original wording of every figure and table caption, the original table
  entries, the shared faculty affiliation, and Acknowledgment wording.
- The approved appendix text, placed in Supplementary Note S1.

The previous optional editorial changes were reversed: shortened abstract,
merged sections, moved Methods, rewritten data/code availability section,
expanded captions, and department-level printed affiliations. The prior
expanded supplementary methods were removed. The original biographies are
preserved separately as author metadata.

## Necessary differences retained

The supplied Springer Nature class and Nature bibliography style replace
IEEE-specific macros and metadata. The main article retains five figures
and three tables; three figures and two tables are in the supplement.
Their text references and numbering follow those locations. The original
appendix is in the supplement rather than in the main manuscript.

Required statements for data availability, author contributions, competing
interests, and correspondence remain. A short generic AI coding disclosure
is retained in Materials and Methods as requested by the journal; the
OpenAI Codex name appears only in the original Acknowledgment. The original
HPC project credit was relocated from an IEEE footnote into an ordinary
acknowledgement paragraph. Author biographies are archived as metadata.

## Verified

`python check_migration.py` passes exact abstract equality, canonical
scientific-body and section-order equality, all original captions,
verbatim appendix preservation, five unchanged numerical tables, eight
unchanged image hashes, 28 citation keys, and byte-identical BibTeX input.
The only exclusions from body equality are the mandatory Methods disclosure,
float placement and formatting, and display-item references moved by quota.

The main manuscript has 19 template pages; the separate supplement
has 4. Both compile without errors, undefined references/citations,
or overfull boxes. The publisher class can emit underfull spacing diagnostics.
Rendering is checked before delivery. No new experiment or inferential
statistical analysis was performed.

The local `sn-nature.bst` compatibility correction is unchanged. The previous
migration and its GitHub commit remain part of the version history. This
record and the current exact source diff supersede the earlier migration
description; the cover letter remains unchanged.
