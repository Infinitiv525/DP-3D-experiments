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

## Editable article source

The ZIP is also extracted under [source/](source/). It contains one complete
`article.tex`, one complete `supplementary.tex`, the unchanged bibliography,
the supplied document class, the local Nature bibliography style, and all
eight figures in their original PNG form, with available SVG versions.
The unmodified publisher bibliography style is retained under `source/bst/`
for comparison with the corrected local copy.

With a TeX distribution providing `latexmk`, run from `source/`:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error article.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
```

The source package was compiled and the rendered PDFs were inspected before
backup. The main article has 19 single-column template pages and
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
Note S1. Original author biographies are archived as
[`source/author_biographies.txt`](source/author_biographies.txt).
Only required publisher formatting, display references, and mandatory
declarations differ from the approved article. No new experimental runs or
inferential results were introduced.

The cover letter records author-confirmed approval, absence of competing
interests, no concurrent journal consideration, and no prior editorial
discussion about this work. It does not nominate reviewers. The letter's
date should be checked when it is actually submitted.

The preceding article and statistical supplement remain at
[`../fno-llm-confirmatory-v1/`](../fno-llm-confirmatory-v1/) and in the
[existing artifact release](https://github.com/Infinitiv525/DP-3D-experiments/releases/tag/fno-llm-confirmatory-v1).
The existing qualification about incomplete end-to-end executed-source
restoration remains in the manuscript. This backup does not imply that this
separate archival task has been completed.

## Integrity

[`backup_manifest.json`](backup_manifest.json) records the relative path,
size, and SHA-256 hash of every other file in this directory. The manifest
excludes itself. A directory-local `.gitattributes` disables line-ending
conversion so archived files can be compared byte for byte with their local
originals. The current migration report and exact change list describe this
minimal adaptation; the initial, more extensively rearranged version remains
available in Git history at commit `0d55cc9`.
