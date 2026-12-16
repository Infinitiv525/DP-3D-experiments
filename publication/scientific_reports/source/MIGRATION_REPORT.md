# Minimal Scientific Reports adaptation: validation record

The authoritative content source is the approved IEEE manuscript
`../ACCESS_latex_template_20260513/article.tex`, SHA-256
`fadd1576bdd71db5ff013d7cb74d763e06d9c4b1b7890b8021b5834d7f0a5d1f`.

## Restored exactly

- The complete 197-word abstract, full title, and keywords.
- All approved scientific methods, results, discussion, and conclusions,
  including all section titles and their original order. The authorized
  source-availability paragraph now records completed restoration accurately.
  Sections 2--5 also include the four supervisor-requested introductory
  sentences before their first subsections.
- Separate Background, Materials and Methods before Results, Evaluation
  and Statistical Analysis, Limitations, Reproducibility and Data
  Availability, and Conclusion.
- Original wording of every figure and table caption, the original table
  entries, the shared faculty affiliation, and Acknowledgment wording.
- The approved appendix text, placed in an unnumbered Supplementary Note.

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

Required statements for code availability, data availability, author contributions, competing
interests, and correspondence remain. A short generic AI coding disclosure
is retained in Materials and Methods as requested by the journal; the
OpenAI Codex name appears only in the original Acknowledgment. The original
HPC project credit was relocated from an IEEE footnote into an ordinary
acknowledgement paragraph. Author biographies are archived as metadata.

## Verified

`python check_migration.py` passes exact abstract equality, canonical
scientific-body equality with the authorized exceptions below, section-order
equality, all original captions,
verbatim appendix preservation, five unchanged numerical tables, eight
unchanged image hashes, 28 citation keys, and byte-identical BibTeX input.
The only exclusions from body equality are the two mandatory Methods
declarations, the authorized update of the source-availability paragraph,
the four documented section introductions, float placement and formatting,
and display-item references moved by quota. The checker verifies that each
of sections 2--5 contains its exact approved introductory sentence before
the first subsection.

## Executed-source restoration

Read-only retrieval from Perun restored all 12 entries of the historical
executed-source manifest with exact SHA-256 matches. The archive also includes
the remaining frozen training dependencies, input metadata, held-out
measurement sources, and the two operational recovery sources: 49 distinct
files verified against the original training/measurement records. Static
inspection found no omitted imports of local experiment modules.

`reproducibility/verify_archive.py` verifies all archived files and the original
hash records using only the Python standard library. The source archive and
the unchanged statistical artifact release serve different purposes. No
clean-machine end-to-end rerun or additional experiment was performed.

The main manuscript has 20 template pages; the separate supplement
has 4. Both compile without errors, undefined references/citations,
or overfull boxes. The publisher class can emit underfull spacing diagnostics.
Rendering is checked before delivery. No new experiment or inferential
statistical analysis was performed.

The local `sn-nature.bst` compatibility correction is unchanged. The previous
migration and its GitHub commit remain part of the version history. This
record and the current exact source diff supersede the earlier migration
description. Author contributions follows References, with Additional
information retained after it. The cover letter wording is unchanged apart
from its updated date, 15 December 2026, in TXT, DOCX, and PDF.

## Data-availability link alignment

The formal Data availability statement contains the exact wording and three
full URLs in `DATA_AVAILABILITY_FOR_PORTAL.txt`, matching the previously
prepared portal text. Source-level comparison checks complete textual equality
after whitespace normalization; the compiled PDF's actual URI targets were
verified. The scientific body, abstract, results, figures, tables, and
bibliography remain unchanged. The additional displayed URLs account for
the change from 19 to 20 template pages. Updating and resubmitting the actual
journal portal remains the corresponding author's action.
