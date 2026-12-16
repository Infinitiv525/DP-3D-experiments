# Scientific Reports: minimal adaptation of the approved IEEE article

The article deliberately retains the approved IEEE abstract, scientific
wording, section titles, and section order, apart from the authorized
source-availability update, required declarations, and four brief section
introductions requested by the supervisor. It uses the supplied `sn-jnl.cls`
and Nature reference style, without adopting the journal's optional
Introduction--Results--Discussion--Methods ordering.

## Documents

- `output/pdf/article_scientific_reports.pdf`: main manuscript.
- `output/pdf/supplementary_information.pdf`: original appendix as
  an unnumbered Supplementary Note, two moved tables, and three moved figures.
- `output/scientific_reports_source.zip`: clean, compilation-only source package
  for submission (14 files; no working notes, diffs, or correspondence).
- `output/cover_letter_scientific_reports.docx` and the corresponding PDF
  under `output/pdf/`: the unchanged, author-confirmed cover letter.
- `zmeny_oproti_IEEE.txt`: the current list of remaining differences.
- `article_ieee_to_scientific_reports.diff`: complete current source diff.
- `article_text_only.diff`: prose comparison excluding formatting and relocation.
- `POSTUP_PRE_NIKU.txt`: registration, upload categories, author metadata, and
  final submission instructions for the corresponding author.
- `DATA_AVAILABILITY_FOR_PORTAL.txt`: exact text to paste into the submission
  system; its complete wording and three URLs match the manuscript statement.
- `TECHNICKA_OPRAVA_ODKAZOV.txt`: instructions and draft response for the
  editorial technical check on data-availability links.
- `reproducibility/`: 49 verified executed source/metadata files and original
  provenance, with a dependency-free integrity verifier.
- `output/executed_experiment_sources.zip`: portable computational-source archive.

## Scientific content and order

The 197-word abstract is reproduced from the approved IEEE version. The
body retains Introduction; Background and Related Work; Materials and
Methods; Evaluation and Statistical Analysis; Results; Discussion;
Limitations and Threats to Validity; Reproducibility and Data Availability;
and Conclusion. All captions and table data retain their original wording.
Sections 2, 3, 4, and 5 each open with one short sentence before their first
subsection; the subsection headings remain in place.

Only display-item references change where a figure or table moved to the
supplement. Five figures and three tables remain in the article. The
approved appendix is preserved verbatim as an unnumbered Supplementary Note because
Scientific Reports requests supplementary appendices as separate files.
Author biographies are preserved verbatim in `author_biographies.txt` as
metadata rather than IEEE biography blocks in the research manuscript.

The Methods section now includes the required Code availability statement.
Author contributions is placed after References, followed by Additional
information. Its wording is unchanged. The cover letter date is
15 December 2026 in TXT, DOCX, and PDF.
Required end statements cover data availability, author contributions,
competing interests, and correspondence. The existing generic disclosure
of AI-assisted software preparation remains in Methods; the tool name is
used only in the unchanged Acknowledgment. The shared faculty affiliation
and original acknowledgement wording have been restored. The original
HPC project footnote is retained as a paragraph in Acknowledgment.
The Data availability statement now displays the three full URLs rather than
relying on numerical bibliography citations. The corresponding plain-text
file is available separately and is excluded from the source ZIP. The compiled manuscript has
20 pages; the supplementary PDF remains 4 pages.

## Build and verification

After extracting `output/scientific_reports_source.zip`, compile the main
entry point `article.tex` and the separate supplement `supplementary.tex`:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error article.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
```

The ZIP contains only the two TeX files, `article_references.bib`, `article.bbl`,
`sn-jnl.cls`, `sn-nature.bst`, and the eight referenced PNG images. Standard
LaTeX packages are supplied by the TeX distribution. No local paths, private
instructions, migration reports, diffs, portal-copy text, build logs, or unused
SVG copies are added. A nonprinting template-migration comment is omitted from
each packaged TeX file; the manuscript text, references, figures, and formal
disclosures are unchanged. Existing working records remain outside this ZIP.

In the full working directory, `python check_migration.py` verifies exact
abstract wording and canonical equality of the
approved scientific body and section order after excluding moved floats,
the two mandatory Methods declarations, the specifically authorized
source-availability update, the four documented section introductions,
and updated display references. It also
checks original captions, appendix text, numerical tables, image hashes,
all 28 citation keys, and byte-identical bibliography data.

The local `sn-nature.bst` contains the documented compatibility fix for
conference entries without editors and roman conference-paper titles.
The original publisher file remains under `bst/`. The one-time conversion
scripts are provenance records; edit the manuscript itself for later work.

## Research records

The existing experiment and statistical reproduction materials remain at
https://github.com/Infinitiv525/DP-3D-experiments and the artifact release
https://github.com/Infinitiv525/DP-3D-experiments/releases/tag/fno-llm-confirmatory-v1.
The 12 files previously listed as awaiting restoration have been retrieved
directly from Perun and match their historical hashes. The archive additionally
includes the remaining frozen runtime dependencies and held-out/recovery code:
49 distinct files verified against the original training and measurement
records. The outdated statement about missing executed sources is updated.
A clean installation and end-to-end rerun have not been performed or claimed.
The Code availability hyperlink pins the restored source archive to commit
`663f88bba32c64af2b46e0c0f6da3fd3adf7ece7`, rather than the mutable main branch.

Journal instructions consulted:
https://www.nature.com/srep/author-instructions/submission-guidelines
