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
- The source bundle contains its own standard-library integrity verifier and
  whole-archive SHA-256 manifest. It does not contain model weights or field
  arrays.
- The Code availability link pins source commit
  `663f88bba32c64af2b46e0c0f6da3fd3adf7ece7`.
- This verification did not rerun searches, training, or held-out measurement.
  Source restoration does not establish a clean-machine end-to-end rerun.
- The original IEEE manuscript and earlier release assets remain unchanged.
