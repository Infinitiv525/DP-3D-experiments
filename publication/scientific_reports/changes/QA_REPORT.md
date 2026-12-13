# Scientific Reports submission-readiness verification

- Both TeX documents compile successfully; the final logs contain no undefined
  citations/references or overfull boxes.
- Main manuscript: 19 pages; Supplementary Information: 4 pages.
- All pages were rendered for visual inspection. Detail views cover the new
  Methods declaration, the revised reproducibility paragraph, and the renamed
  supplementary heading. Text, figures, tables, page boundaries, and references
  remain readable without clipping or overlap.
- `check_migration.py` passes: the original 197-word abstract, section order,
  every original caption, appendix text, five numerical tables, eight figure
  hashes, and all 28 bibliography keys are retained. The bibliography source
  is byte-identical to the approved IEEE version.
- The only authorized changes within the scientific body are the mandatory
  Methods declarations and the source-restoration availability update.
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
