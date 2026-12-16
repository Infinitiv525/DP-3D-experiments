# Scientific Reports manuscript and submission materials

**Local Large Language Models for Fourier Neural Operator Hyperparameter
Selection: A Controlled Study of Steady 3D Flow**

Authors: Lukáš Tomaščík, Norbert Ádám, and Nikola Tomaščíková.
Corresponding author: Nikola Tomaščíková, nikola.tomascikova@tuke.sk.

This directory backs up the manuscript migrated to the Springer Nature
template for **Scientific Reports**, its Supplementary Information, cover
letter, and exact change record relative to the preceding IEEE Access
manuscript. Uploading these files is a research backup, not a journal
submission or acceptance.

## Read the documents

- [Main article PDF](manuscript/article_scientific_reports.pdf)
- [Supplementary Information PDF](manuscript/supplementary_information.pdf)
- Cover letter: [PDF](cover_letter/cover_letter_scientific_reports.pdf),
  [editable Word document](cover_letter/cover_letter_scientific_reports.docx),
  [plain text](cover_letter/cover_letter_scientific_reports.txt)
- [Detailed Slovak change list](changes/zmeny_oproti_IEEE.txt)
- [Full manuscript source comparison](changes/article_ieee_to_scientific_reports.diff)
- [Article text-only comparison](changes/article_text_only.diff), excluding LaTeX formatting,
  display renumbering, and relocation of unchanged passages
- [Bibliography-style compatibility fix](changes/sn_nature_style_changes.diff)
- [Migration and validation report](changes/MIGRATION_REPORT.md)
- [Portable LaTeX source ZIP](archives/scientific_reports_source.zip)
- [Executed experiment sources and verification guide](reproducibility/README.md)
- [Portable experiment source ZIP](archives/executed_experiment_sources.zip)
- [Submission-readiness changes](changes/PRIPRAVA_NA_ODOSLANIE.txt)
- [Submission instructions for Nikola](changes/POSTUP_PRE_NIKU.txt)
- [Exact Data availability text for the portal](source/DATA_AVAILABILITY_FOR_PORTAL.txt)
- [Data-link technical-check correction and response](changes/TECHNICKA_OPRAVA_ODKAZOV.txt)
- [Final PDF and content verification](changes/QA_REPORT.md)

## Editable article source

The [submission source ZIP](archives/scientific_reports_source.zip) contains
exactly 14 files: `article.tex`, `supplementary.tex`, `article_references.bib`,
`article.bbl`, `sn-jnl.cls`, `sn-nature.bst`, and the eight referenced PNG
figures. It excludes working notes, correspondence, migration reports, diffs,
submission instructions, build logs, portal-copy text, and unused SVG files.
Only a nonprinting template-migration comment is omitted from the packaged TeX
files. Scientific text and formal disclosures are unchanged.

The broader [source backup](source/) additionally retains working records and
original image alternatives; it is not the submission ZIP. The unmodified
publisher bibliography style is retained under `source/bst/` for comparison
with the corrected local copy.

After extracting the ZIP into an empty folder, use a standard TeX distribution
providing `latexmk` and run from that folder (the main entry point is `article.tex`):

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error article.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
```

The source package was compiled and the rendered PDFs were inspected before
backup. The main article has 20 single-column template pages and
Supplementary Information has 4 pages. These are author-template page counts,
not the publisher's final typeset pagination.

## Version and scientific scope

The current version restores the approved IEEE article's complete 197-word
abstract, scientific wording, section titles, and section order. Materials
and Methods precedes Results; Background, Limitations, Reproducibility,
and Conclusion remain separate. The optional Scientific Reports section
reordering and editorial rewrites from the first migration were reversed.

All original captions, numerical tables, equations, 28 bibliography records,
and eight figure images are retained. The main manuscript uses five figures
and three tables; the remaining three figures and two tables are in the
supplement. The original appendix is preserved verbatim as Supplementary
Note without a number. Original author biographies are archived as
[`source/author_biographies.txt`](source/author_biographies.txt).
Only required publisher formatting, display references, mandatory declarations,
the authorized source-restoration availability update, and four brief section
introductions requested by the supervisor differ from the
approved article. The Methods section includes Code availability with a
permanent link to the executed-source archive commit. No new experimental runs or
inferential results were introduced.

Sections 2--5 each contain one short introductory sentence between the main
section heading and its first subsection heading. Subsection titles and
numbering are retained.
Author contributions follows References, with Additional information after
it. The statement wording is retained.

For the data-link technical check, the formal Data availability paragraph
displays the exact three complete URLs and the same wording as the saved
portal-copy text. PDF URI targets have been verified. This replaces the
earlier availability paragraph that relied on numerical bibliography citations.
The scientific body and reported results are unchanged. The expanded statement
accounts for the change from 19 to 20 template pages. The corresponding author
must upload the corrected manuscript and copy the canonical statement into
the existing journal submission; this GitHub update does not edit that portal.

The cover letter records author-confirmed approval, absence of competing
interests, no concurrent journal consideration, and no prior editorial
discussion about this work. It does not nominate reviewers. The letter's
date is 15 December 2026 in the TXT, DOCX, and PDF versions. If submission
takes place on a later day, update the letter date accordingly.

The preceding article and statistical supplement remain at
[`../fno-llm-confirmatory-v1/`](../fno-llm-confirmatory-v1/) and in the
[existing artifact release](https://github.com/Infinitiv525/DP-3D-experiments/releases/tag/fno-llm-confirmatory-v1).
All 12 previously missing executed-source entries have been retrieved directly
from Perun and match their historical SHA-256 values. Including dependencies,
input metadata, held-out measurement, and recovery code, 49 distinct files
were restored and verified against the original frozen records. The outdated
source-restoration statement is updated in the manuscript. The Code
availability hyperlink pins the source archive to commit
[`663f88bba32c64af2b46e0c0f6da3fd3adf7ece7`](https://github.com/Infinitiv525/DP-3D-experiments/tree/663f88bba32c64af2b46e0c0f6da3fd3adf7ece7/publication/scientific_reports/reproducibility).
The source bundle is separate from the existing statistical artifact release.
Its standard-library verifier checks every archived file and the original
hash records. No clean-machine installation or end-to-end rerun is claimed.

## Integrity

[`backup_manifest.json`](backup_manifest.json) records the relative path,
size, and SHA-256 hash of every other file in this directory. The manifest
excludes itself. A directory-local `.gitattributes` disables line-ending
conversion so archived files can be compared byte for byte with their local
originals. The current migration report and exact change list describe this
minimal adaptation; the initial, more extensively rearranged version remains
available in Git history at commit `0d55cc9`.
