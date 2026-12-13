"""Verify the complete source archive without importing experiment code."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / 'SOURCE_ARCHIVE_MANIFEST.json').read_text(encoding='utf-8'))
expected_paths = {row['path'] for row in manifest['files']}
actual_paths = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()
                and p.name != 'SOURCE_ARCHIVE_MANIFEST.json'
                and '__pycache__' not in p.parts}
assert actual_paths == expected_paths, 'Archive entries differ from the manifest'
for row in manifest['files']:
    data = (ROOT / row['path']).read_bytes()
    assert len(data) == row['bytes'], 'Size mismatch: ' + row['path']
    assert hashlib.sha256(data).hexdigest() == row['sha256'], 'Hash mismatch: ' + row['path']

prefix = '/mnt/project/perun2601449/dp_llm_cfd/'
freeze = json.loads((ROOT / 'provenance/training_release_freeze.json').read_text())
measurement = json.loads((ROOT / 'provenance/measurement_authorization.json').read_text())
recovery = json.loads((ROOT / 'provenance/measurement_recovery_authorization.json').read_text())
sources = dict(freeze['source_files'])
for name, sha in measurement['payload']['sources'].items():
    assert name not in sources or sources[name] == sha, 'Conflicting source version'
    sources[name] = sha
sources[prefix + 'test/training/recover_confirmatory_accuracy_group_v1.py'] = recovery['payload']['recovery_worker_sha256']
sources[prefix + 'test/scripts/122_confirmatory_measurement_recovery.sbatch'] = recovery['payload']['recovery_sbatch_sha256']
assert len(sources) == 49
for name, sha in sources.items():
    assert name.startswith(prefix)
    assert hashlib.sha256((ROOT / 'executed_sources' / name.removeprefix(prefix)).read_bytes()).hexdigest() == sha, name
historical = (ROOT / 'provenance/original_EXECUTED_SOURCE_MANIFEST.md').read_text(encoding='utf-8')
rows = re.findall(r'\| `([^`]+)` \| `([0-9a-f]{64})` \|', historical)
assert len(rows) == 12
for rel, sha in rows:
    assert hashlib.sha256((ROOT / 'executed_sources' / rel).read_bytes()).hexdigest() == sha, rel
print(json.dumps(dict(status='PASS', archive_files_verified=len(manifest['files']) + 1,
                      frozen_source_files_verified=len(sources),
                      historical_manifest_entries_verified=len(rows),
                      experiment_executed=False), indent=2))
