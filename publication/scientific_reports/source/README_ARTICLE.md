# Scientific Reports: minimal adaptation of the approved IEEE article

The article deliberately retains the approved IEEE abstract, scientific
wording, section titles, and section order. It uses the supplied `sn-jnl.cls`
and Nature reference style, without adopting the journal's optional
Introduction--Results--Discussion--Methods ordering.

## Documents

- `output/pdf/article_scientific_reports.pdf`: main manuscript.
- `output/pdf/supplementary_information.pdf`: original appendix as
  Supplementary Note S1, two moved tables, and three moved figures.
- `output/scientific_reports_source.zip`: portable source package.
- `output/cover_letter_scientific_reports.docx` and the corresponding PDF
  under `output/pdf/`: the unchanged, author-confirmed cover letter.
- `zmeny_oproti_IEEE.txt`: the current list of remaining differences.
- `article_ieee_to_scientific_reports.diff`: complete current source diff.

## Scientific content and order

The 197-word abstract is reproduced from the approved IEEE version. The
body retains Introduction; Background and Related Work; Materials and
Methods; Evaluation and Statistical Analysis; Results; Discussion;
Limitations and Threats to Validity; Reproducibility and Data Availability;
and Conclusion. All captions and table data retain their original wording.

Only display-item references change where a figure or table moved to the
supplement. Five figures and three tables remain in the article. The
approved appendix is preserved verbatim as Supplementary Note S1 because
Scientific Reports requests supplementary appendices as separate files.
Author biographies are preserved verbatim in `author_biographies.txt` as
metadata rather than IEEE biography blocks in the research manuscript.

Required end statements cover data availability, author contributions,
competing interests, and correspondence. The existing generic disclosure
of AI-assisted software preparation remains in Methods; the tool name is
used only in the unchanged Acknowledgment. The shared faculty affiliation
and original acknowledgement wording have been restored. The original
HPC project footnote is retained as a paragraph in Acknowledgment.

## Build and verification

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error article.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
python check_migration.py
```

The checker verifies exact abstract wording and canonical equality of the
entire approved scientific body and section order after excluding moved
floats, mandatory AI disclosure, and updated display references. It also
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
The approved limitations on end-to-end reruns remain unchanged in the text.

Journal instructions consulted:
https://www.nature.com/srep/author-instructions/submission-guidelines
