# Executed FNO--LLM experiment sources

This archive supplies the original code and small metadata used in the main
15-repeat, steady-3D FlowBench experiment. Files were retrieved read-only from
Perun and verified against the source hashes frozen before training and
held-out measurement. No training, search, or measurement job was started
during restoration. The manuscript's experimental results are unchanged.

## Contents and provenance

- `executed_sources/` preserves the original project-relative paths and bytes.
  It contains 49 distinct files: the union of 39 training-freeze entries,
  13 measurement-authorization entries, and two recovery entries. Five entries
  occur in both the training and measurement lists. These counts include
  Python code, Slurm scripts, protocol/configuration files, and small metadata.
- The archived code covers the FNO architecture, supervised/physics-weighted
  training, random/TPE/LLM search, exact LLM prompt and reply parsing, final
  held-out measurement, operational recovery, and original protocol tests.
- Small input metadata include the geometry split, train-only normalization,
  processed-data audit, pinned LLM preparation records, and asset identities.
  Neither FlowBench field arrays nor neural-network/LLM weights are included.
- `provenance/training_release_freeze.json` is the original 39-entry freeze
  and records the two original Python/package environments.
- `provenance/measurement_authorization.json` and
  `provenance/measurement_recovery_authorization.json` preserve the independent
  measurement and recovery source hashes.
- `provenance/perun_source_verification.json` maps all 49 restored files to
  their expected SHA-256 values and the frozen record that identifies them.
- `provenance/original_EXECUTED_SOURCE_MANIFEST.md` preserves the earlier
  12-file manifest verbatim. Its statement that sources still need restoration
  is historical; all 12 entries are now present and verified in this archive.
- `provenance/restoration_receipt.json` records retrieval and verification.
- `SOURCE_ARCHIVE_MANIFEST.json` gives the size and SHA-256 of every archive
  file except itself. The portable ZIP contains the same files.

## Verify without installing the experiment dependencies

From this directory, using Python 3.10 or later:

```text
python verify_archive.py
```

The verifier uses only Python's standard library. It checks every archived
file, all three original source-hash records, and all 12 entries of the
historical manifest. It does not import the experiment, open field arrays,
load weights, connect to Perun, or submit Slurm jobs.

## Inspect or reuse the implementation

Start with `executed_sources/test/config/flowbench_confirmatory_20261202.json`.
The FNO is defined in `test/training/fno_model.py`; the main trainer is
`test/training/train_flowbench_confirmatory.py`; search orchestration is in
`test/llm/confirmatory_execution.py`; the exact prompt and response contract
are in `test/llm/configurator_contract_v3.py`; held-out evaluation is in
`test/training/measure_confirmatory_accuracy_v1.py`.

Statistics can be reproduced from the separate frozen inputs and scripts in
the existing `fno-llm-confirmatory-v1` artifact release:
https://github.com/Infinitiv525/DP-3D-experiments/releases/tag/fno-llm-confirmatory-v1

The original implementation targets Linux, Slurm, NVIDIA H200 GPUs, and the
recorded Python environments. Some operational files retain absolute Perun
paths and historical authorization/budget guards. Preserve these archived
originals; adapt deployment paths in a separate working copy when porting to
another system. Full execution also requires the pinned external FlowBench
inputs, their documented preprocessing, and the four local LLM checkpoints.
The data split, normalization, model revisions, package versions, and input
asset hashes are retained here; preprocessing/history materials also remain
in the research repository. Respect the dataset authors' CC BY-NC 4.0 terms.

The historical operational consent records document the reported experiment;
they do not authorize a fresh allocation or a new experiment. No clean-machine
installation or end-to-end rerun is claimed by this restoration. Source
integrity and reproduction of the published statistical analysis are separate
checks.
