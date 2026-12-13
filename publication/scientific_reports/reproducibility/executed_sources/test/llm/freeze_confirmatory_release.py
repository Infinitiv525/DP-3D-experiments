"""Freeze and authorize the prospective 15-repeat train/validation extension.

This command runs CPU regression tests, pins all runtime sources and inputs,
and reuses the already stream-verified immutable asset receipt only after its
record and every asset metadata tuple are revalidated. It submits no job and
never reads held-out target values.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from confirmatory_protocol import (read, digest, validate_manifest, shared_plan,
    search_plan, require_authorization, CONFIRMATORY_REPEATS)
from confirmatory_execution import runtime_paths, verify_runtime_freeze
from confirmatory_workflow import atomic
from configurator_contract_v3 import SYSTEM_SHA256
from configurator_transport_v1 import POLICY


PACKAGES = ['numpy', 'torch', 'optuna', 'psutil', 'transformers', 'safetensors',
            'tokenizers', 'mistral-common', 'accelerate', 'huggingface-hub']
CONSENT = ('User message in the dissertation chat on 2026-12-02: '
    '"Vytvor to teda, ideme to vylepsit ... chcem mat statisticky vyznamnu studiu". '
    'Authorization is limited to the locked 15-new-repeat confirmatory train/validation '
    'extension with a 250 GPU-hour safety cap. Statistical significance is not guaranteed; '
    'held-out test execution remains separately gated.')


def environment(python):
    code = ('import importlib.metadata as m,json,platform,sys\nout={}\nfor p in ' + repr(PACKAGES) +
            ':\n try: out[p]=m.version(p)\n except m.PackageNotFoundError: out[p]=None\n' +
            'print(json.dumps(dict(prefix=sys.prefix,python=platform.python_version(),packages=out)))')
    return json.loads(subprocess.run([str(python), '-B', '-c', code], check=True,
        capture_output=True, text=True, timeout=60).stdout)


def run_tests(root, python, output):
    modules = ['test_confirmatory_protocol', 'test_confirmatory_workflow',
               'test_confirmatory_statistics']
    result = subprocess.run([str(python), '-B', '-m', 'unittest', '-v', *modules],
        cwd=root / 'test/llm', capture_output=True, text=True, timeout=300)
    atomic(output, dict(status='PASS' if result.returncode == 0 else 'FAIL',
        modules=modules, returncode=result.returncode, stdout=result.stdout,
        stderr=result.stderr))
    if result.returncode: raise RuntimeError('Confirmatory CPU regression failed')


def run(a):
    started = time.perf_counter(); manifest = read(a.manifest); validate_manifest(manifest)
    if (not manifest['execution_ready'] or manifest['not_yet_released']
        or manifest['test_execution_released'] or manifest['confirmatory_repeats'] != CONFIRMATORY_REPEATS
        or manifest['shared_release_policy'] != 'release_r0_s00_first_then_verify_before_releasing_remaining44'):
        raise ValueError('Locked train/validation-only confirmatory release required')
    a.output.mkdir(parents=True, exist_ok=False)
    python = a.root / 'envs/llm-feasibility-20261021/bin/python'
    run_tests(a.root, python, a.output / 'cpu_checks.json')

    sources = runtime_paths(a.root, manifest)
    sources.update(str(a.root / 'test/llm' / name) for name in (
        'confirmatory_statistics.py', 'test_confirmatory_protocol.py',
        'test_confirmatory_workflow.py', 'test_confirmatory_statistics.py',
        'freeze_confirmatory_release.py'))
    sources.update(str(a.root / relative) for relative in (
        'test/config/flowbench_confirmatory_20261202.json',
        'test/confirmatory_extension_20261202_v1/protokol.txt',
        'test/confirmatory_extension_20261202_v1/power_plan.json'))

    data = a.root / manifest['dataset_relative']
    audit = read(data / 'pressure_gauge_audit.json')
    if (audit['status'] != 'FLOWBENCH_NATIVE_GAUGE64_CACHE_COMPLETE'
        or audit['source_revision'] != manifest['revision']
        or digest(data / 'split.json') != manifest['split_sha256']):
        raise ValueError('Audited dataset identity differs')
    normalization = read(a.root / manifest['normalization_source_relative'])
    if (normalization['identity']['split_sha256'] != manifest['split_sha256']
        or normalization['identity']['audit_sha256'] != digest(data / 'pressure_gauge_audit.json')):
        raise ValueError('Frozen train-only normalization differs')

    original = a.root / 'results/llm_search_prepare/main_release_124502'
    original_freeze = read(original / 'freeze.json')
    receipt = original / 'asset_receipt.json'
    if (original_freeze['status'] != 'MAIN_SOURCE_FREEZE_PASSED'
        or original_freeze['asset_receipt_path'] != str(receipt)
        or read(receipt)['status'] != 'ALL_MODEL_AND_CACHE_FILES_REHASHED'):
        raise ValueError('Original stream-verified asset receipt is unavailable')
    sources.update((str(original / 'freeze.json'), str(receipt)))

    envs = [environment(a.root / 'envs' / name / 'bin/python')
            for name in ('llm-feasibility-20261021', 'training-torch-2.12-cu130')]
    freeze = dict(status='CONFIRMATORY_SOURCE_FREEZE_PASSED',
        manifest_file_sha256=digest(a.manifest),
        source_files={path: digest(path) for path in sorted(sources)},
        asset_receipt_path=str(receipt), inherited_asset_receipt_sha256=digest(receipt),
        original_freeze_sha256=digest(original / 'freeze.json'),
        environments={e['prefix']: {k: v for k, v in e.items() if k != 'prefix'} for e in envs},
        system_prompt_sha256=SYSTEM_SHA256, transport_policy=POLICY,
        cpu_checks_sha256=digest(a.output / 'cpu_checks.json'),
        scope='15 new prospective train/validation search repeats; historical pilot excluded; test not released')
    verify_runtime_freeze(a.root, manifest, freeze)
    freeze_path = a.output / 'freeze.json'; atomic(freeze_path, freeze)
    authorization_path = a.output / 'authorization.json'
    atomic(authorization_path, dict(approved=True,
        gpu_hours_cap=manifest['global_physical_gpu_hours_cap'],
        confirmatory_primary_repeats=CONFIRMATORY_REPEATS,
        manifest_file_sha256=digest(a.manifest), freeze_file_sha256=digest(freeze_path),
        user_consent_reference=CONSENT, test_execution_approved=False))
    require_authorization(a.manifest, freeze_path, authorization_path)

    atomic(a.output / 'shared_plan.json', shared_plan(manifest))
    atomic(a.output / 'search_plan.json', search_plan(manifest))
    shutil.copyfile(a.manifest, a.output / 'manifest.json')
    snapshots = a.output / 'sources'; snapshots.mkdir()
    for source in sources:
        path = Path(source)
        if path.is_relative_to(a.root / 'test'):
            destination = snapshots / path.relative_to(a.root / 'test')
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
    atomic(a.output / 'summary.json', dict(status='CONFIRMATORY_TRAIN_VALIDATION_RELEASE_PASSED',
        confirmatory_repeats=CONFIRMATORY_REPEATS, historical_pilot_repeats_in_primary=0,
        shared_jobs=len(shared_plan(manifest)), search_jobs=len(search_plan(manifest)),
        freeze_sha256=digest(freeze_path), authorization_sha256=digest(authorization_path),
        manifest_sha256=digest(a.manifest), gpu_hours_cap=manifest['global_physical_gpu_hours_cap'],
        gpu_jobs_submitted=0, test_execution_released=False,
        asset_policy='inherit prior full hashes; revalidate immutable receipt and all size/mtime/inode tuples',
        elapsed_seconds=time.perf_counter() - started, user_consent_reference=CONSENT))
    print('CONFIRMATORY_TRAIN_VALIDATION_RELEASE_PASSED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('root', 'manifest', 'output'): parser.add_argument('--' + key, type=Path, required=True)
    run(parser.parse_args())
