# FNO–LLM confirmatory article archive

This directory freezes the article and statistical supplement for:

> Lukáš Tomaščík, Norbert Ádám, and Nikola Tomaščíková, “Local Large
> Language Models for Fourier Neural Operator Hyperparameter Selection: A
> Controlled Study of Steady 3D Flow.”

## Confirmatory design

- 15 new independent search repeats per adaptive method; three pilot repeats
  are excluded from confirmatory inference.
- Methods: random search, TPE, Qwen3-8B, Ministral-3-8B-Instruct-2512,
  Phi-4-mini-instruct, and Granite-3.3-8B-Instruct, plus a descriptive manual
  reference.
- 12 counted trials per adaptive search and five common final-training seeds.
- 90 confirmatory searches, 455 logical final references, 235 distinct physical
  final FNOs, and 35,250 held-out model-case rows.
- Exact paired sign-flip tests over all 32,768 assignments, Bonferroni
  family-wise correction over four LLM–TPE contrasts, and paired-repeat 98.75%
  bootstrap intervals with 10,000 replicates.
- Main result: TPE achieved the lowest held-out score; all four local LLM
  selectors were significantly worse than TPE under the frozen protocol.

## Files

- `article_ieee_access.pdf`: 10-page PDF returned with `Success` by the official
  IEEE PDF Checker for IEEE Access.
- `ieee_access_submission_source_confirmatory_v3.zip`: complete LaTeX source,
  bibliography, template assets, used figures, and manuscript documentation.
- `ieee_access_statistical_supplement_confirmatory_v3.zip`: frozen compact
  inputs, audited aggregates, scripts, generated tables, reproducibility record,
  and retained IEEE validation evidence.
- `IEEE_EXTERNAL_CHECKS.md`: official IEEE LaTeX Analyzer, Reference Preparation
  Assistant, and PDF Checker results.
- `SHA256SUMS.txt`: checksums for the three submission artifacts.

The source ZIP rebuilds without undefined citations or references, and the
supplement reproduction entry point returns `PASS`. The official IEEE LaTeX
Analyzer final rerun reported 0 errors and 0 warnings; the Reference Preparation
Assistant recheck returned no warning report; and the PDF Checker returned
`Success`.

External FlowBench arrays and original LLM weights are not redistributed. The
base experiment implementation is commit
`09e1ac014dd12a2a2c53aacbc204f9f53c652803` in this repository. No Zenodo or
other DOI archive is connected to this release at this stage.
