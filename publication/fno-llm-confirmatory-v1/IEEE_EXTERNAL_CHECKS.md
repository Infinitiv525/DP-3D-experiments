# IEEE external validation record

This record documents checks performed with the official IEEE author tools.
It is evidence for pre-submission quality assurance, not proof of acceptance or
submission to IEEE Access.

## IEEE LaTeX Analyzer

- Service: <https://latexqc.ieee.org/>
- Publication selected: IEEE Access (publication identifier 602)
- Checked package main file: `article.tex`
- Initial conversion identifier: `sequence-210249-attempt-1` (4 December 2026)
- Final conversion identifier: `sequence-211223-attempt-1` (8 December 2026)
- Final checked ZIP: 66 files, SHA-256
  `a6c6eca67fbb299b4d5813619882b324f5d1a5feadaa55895adbe6cda7fe981f`
- Final result: PASS, 0 errors, 0 warnings

The Analyzer independently compiled the complete source package and returned a
PDF. The final rerun includes the corrected SLLMBO DOI and the completed
external-check record. No article was submitted to a journal through this
service.

## IEEE Reference Preparation Assistant

- Service: <https://refassist.ieee.org/>
- Input: the 28-item compiled bibliography (`article.bbl`)
- Initial job: `7fbcba06-5c23-4737-bdf0-6db908276b81`
- Initial result archive SHA-256:
  `6223ac4c740e187bbca35c41133df0fc4e0557e66498e61589d7573fd35c95e0`
- Initial finding: the SLLMBO reference was matched to Crossref DOI
  `10.2139/ssrn.5362197` by an exact title match. Crossref metadata were checked
  separately and confirmed the same title and both cited authors.
- Action: the bibliography entry was updated to the permanent SSRN DOI record.
- Recheck job: `c2b9bddd-d817-42c9-95fb-20110fad846a`
- Recheck result archive SHA-256:
  `2cab2c5e20e19323d29ce092de315efbdecd508613d1bce650853ed60601455c`
- Recheck result: PASS. The returned archive contains the processed reference
  list and no warning report.

The automatically rewritten reference list was not copied wholesale into the
article because it introduced inferior formatting in otherwise valid entries.
Only the independently verified DOI correction was adopted.

## IEEE PDF Checker

- Service: <https://ieee-pdfchecker.org/>
- Publication selected: IEEE Access
- Paper identifier / validated file: `2026007667.pdf`
- Completed: 8 December 2026
- Uploaded source file: `article.pdf`, 1,551,375 bytes
- Uploaded source SHA-256:
  `78b047983700d1c32e9e0d98bd45465c565532f3a4b2abe349eb43a253dfc7d4`
- Service result: PASS (`Success`)
- Downloaded validated file retained as
  `ieee_checks/2026007667_ieee_validated.pdf`
- Validated-file SHA-256:
  `b03a5603758268bd233f68fdc754e2b43bec75bc59fa3fd96192feab6c14b220`

The service-returned PDF has 10 pages, uses PDF 1.5, is not encrypted, and has
all 19 fonts embedded and subset. Text extraction from the uploaded local PDF
and the service-returned PDF is byte-identical; their binary hashes differ
because the checker produced a new validated file. This check is a technical
validation and is not a journal submission or acceptance decision.
