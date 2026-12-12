# Scientific Reports manuscript

The prepared manuscript is `article.tex`; `sn-article.tex` remains the
publisher's unmodified example. The main article uses `sn-jnl.cls` with
`sn-nature` references. `supplementary.tex` produces the separate Supplementary
Information document. Both are self-contained LaTeX documents.

## Read the article

- `output/pdf/article_scientific_reports.pdf`: main manuscript.
- `output/pdf/supplementary_information.pdf`: supplementary methods, two tables,
  and three figures.
- `output/scientific_reports_source.zip`: portable manuscript source package.

## Build

Run in this directory with a current TeX distribution:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error article.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
```

The local `sn-nature.bst` must accompany the source. It contains a narrow fix
for a bug in the template's supplied style when a conference entry has no
editors; the original supplied file is preserved under `bst/`. The fix retains
conference names and uses roman type for conference-paper titles. Bibliographic
records in `article_references.bib` are byte-for-byte identical to the existing
IEEE manuscript bibliography. Do not substitute the unpatched style without
checking compilation.

## Migration decisions

The manuscript follows Introduction, Results, Discussion, and Methods.
Background remains in the Introduction, without subheadings. Limitations and
the concluding interpretation form part of Discussion. Data availability,
Code availability, Acknowledgements, Author contributions, and Additional
information are explicit end sections. Nikola Tomaščíková remains the
corresponding author. The author contributions and absence of competing
interests were confirmed by the submitting author during migration.

The main article has five figures and three editable tables. The auxiliary
accuracy plot, decision-cost plot, latency plot, implementation table, and
proposal-audit table moved to Supplementary Information. No result or
statistical test was replaced or recalculated for this formatting migration.

The original IEEE folder and supplied example template remain available.
`migration_manifest.json` maps the retained and moved display items and pins
the input source and bibliography hashes. `MIGRATION_REPORT.md` records checks
and outstanding submission work. `prepare_migration.py` is the one-time
conversion record, not the current manuscript source; it refuses to overwrite
existing migrated files.

## Research artifacts

The dataset, trained networks, frozen numerical records, and statistical
reproduction scripts remain in the existing research archive:

- https://github.com/Infinitiv525/DP-3D-experiments
- https://github.com/Infinitiv525/DP-3D-experiments/releases/tag/fno-llm-confirmatory-v1

The public archive currently supports statistical reproduction from frozen
records. The remaining executed-source restoration identified in the previous
manuscript is still required before claiming complete end-to-end reruns.

## Before journal submission

Have all authors approve the manuscript and their individual contributions.
Prepare the journal cover letter, verify the scope of the published artifact
release, and upload the new main manuscript, separate Supplementary
Information, figure files, and LaTeX source through the journal portal.
Migration does not submit the article, create a new public release, or change
the archived experimental results.

Journal instructions consulted:
https://www.nature.com/srep/author-instructions/submission-guidelines
