# Scientific Reports submission-readiness verification

- Both TeX documents compile successfully; the final logs contain no undefined
  citations/references or overfull boxes.
- Main manuscript: 20 pages; Supplementary Information: 4 pages.
- The Data availability statement matches the entire canonical portal-copy
  text after whitespace normalization. Its three full URLs are identical
  in the TeX statement and plain-text file; the compiled PDF's URI targets
  have also been checked.
- Author contributions follows References in the compiled manuscript;
  Additional information remains after Author contributions.
- The cover letter remains one page, with date 15 December 2026 in its
  TXT, DOCX, and rendered PDF versions. The existing document formatting
  and all other cover-letter wording are retained.
- All pages of the updated manuscript were rendered for visual inspection.
  Detail views cover the expanded Data availability statement and final
  declarations. The four section introductions requested by the supervisor
  remain verified.
  The earlier Methods declaration, reproducibility paragraph, and renamed
  supplementary heading remain verified. Text, figures, tables, page boundaries, and references
  remain readable without clipping or overlap.
- `check_migration.py` passes: the original 197-word abstract, section order,
  every original caption, appendix text, five numerical tables, eight figure
  hashes, and all 28 bibliography keys are retained. The bibliography source
  is byte-identical to the approved IEEE version.
- The authorized changes within the scientific body are the mandatory
  Methods declarations, the source-restoration availability update, and four
  short introductory sentences before the first subsections of sections 2--5.
- All 49 archived source/metadata files match the original frozen training,
  held-out measurement, or recovery records; all 12 historical manifest entries
  match as well. Static local-module dependency inspection passed.
- The computational-source bundle contains its own standard-library integrity verifier and
  whole-archive SHA-256 manifest. It does not contain model weights or field
  arrays.
- The Code availability link pins source commit
  `663f88bba32c64af2b46e0c0f6da3fd3adf7ece7`.
- This verification did not rerun searches, training, or held-out measurement.
  Source restoration does not establish a clean-machine end-to-end rerun.
- The original IEEE manuscript and earlier release assets remain unchanged.

## Clean manuscript source ZIP

- `output/scientific_reports_source.zip` contains exactly 14 compilation files:
  the main and supplementary TeX documents, bibliography source and generated
  bibliography, publisher class, the local Nature bibliography style, and
  eight referenced PNG figures.
- Working notes, author-metadata notes, migration reports, diffs, portal-copy
  text, correspondence, scripts, build logs, and unused SVG files are excluded.
  Only the nonprinting first-line template-migration comment is omitted from
  the packaged TeX copies. Scientific text and the approved formal disclosure
  are retained. The working manuscript files are unchanged.
- The archive was checked against an explicit file allowlist and byte-compared
  with its source files after the stated first-line omission. ZIP integrity
  checks passed.
- Both entry points were rebuilt from the ZIP in a fresh directory, including
  a successful BibTeX run. The bibliography rebuilt byte for byte.
- Rebuilt PDFs contain 20 and 4 pages. Their full `pdftotext -layout` output is
  byte-identical to the current deliverable PDFs. Neither final build log has
  undefined references/citations or overfull boxes.
- Archive size: 1,214,247 bytes. SHA-256:
  `bca5d91c1c1685f232eec76aeb1418a768dbe5693e43a0c96dcb60da6ab7aca8`.
