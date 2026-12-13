"""Explicit confirmatory-stage submission, accounting, and final catalog sealing.

All stage allocations are reserved and submitted on hold before any release.
Uncertain submission/release never retries or refunds automatically.
"""
import argparse
from pathlib import Path
import subprocess

from confirmatory_protocol import read, digest, identity, require_authorization, search_plan, final_plan
from confirmatory_workflow import atomic, final_catalog
from confirmatory_execution import budget_config, stage_jobs, load_task, verify_runtime_freeze
from allocation_budget import PhysicalBudget
from settle_allocation_uid import verify_user_display

TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'DEADLINE'}


def command(argv):
    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=30).stdout.strip()


def submit_batch(ledger, jobs, submit, release):
    """Callbacks permit CPU fault injection against the real allocation ledger."""
    labels = [j['stage'] + ':' + j['label'] for j in jobs]
    if len(set(labels)) != len(labels) or not labels: raise ValueError('Nonempty distinct batch required')
    if any(r['label'] in labels for r in ledger.state['allocations']):
        raise RuntimeError('Batch already reserved; reconcile, never blindly resubmit')
    total = sum(j['seconds'] + 1 for j in jobs)
    if total > ledger.report()['available_gpu_seconds']:
        raise RuntimeError('Whole balanced stage does not fit remaining GPU budget; nothing submitted')
    for label, job in zip(labels, jobs, strict=True): ledger.reserve(label, 1, job['seconds'])
    ids = []
    for label, job in zip(labels, jobs, strict=True):
        job_id = submit(job)
        ledger.attach(label, job_id); ids.append(job_id)
    # A failure above leaves all submitted work held, and reservations intact.
    for job_id in ids: release(job_id)
    return ids


def reconcile(ledger, query=command):
    for row in ledger.state['allocations']:
        if row['status'] == 'settled': continue
        if row['job_id'] is None: raise RuntimeError('Unattached reservation: manual reconciliation required')
        raw = query(['scontrol', 'show', 'job', '-o', row['job_id']])
        normalized, proof = verify_user_display(raw, ledger.spec['identity']['user'])
        import re
        state = dict(re.findall(r'(?:^|\s)(\w+)=([^\s]+)', raw)).get('JobState')
        if state not in TERMINAL: continue  # Still running/held: full cap stays reserved.
        ledger.settle(row['label'], normalized)
        row['scheduler_uid_proof'] = proof; ledger.save()


def main(a):
    manifest, freeze, approval = require_authorization(a.manifest, a.freeze, a.authorization)
    verify_runtime_freeze(a.root, manifest, freeze)
    provenance = dict(freeze_sha256=digest(a.freeze), authorization_sha256=digest(a.authorization))
    a.output.mkdir(parents=True, exist_ok=True)
    ready_to_release = []
    with PhysicalBudget(a.output / 'physical_budget', **budget_config(a.manifest, a.freeze)) as ledger:
        reconcile(ledger)
        if a.action == 'submit':
            previous = {'search': 'shared', 'final': 'search'}.get(a.stage)
            if previous:
                expected = stage_jobs(manifest, previous, a.output, provenance)
                labels = {previous + ':' + j['label'] for j in expected}
                settled = {r['label'] for r in ledger.state['allocations'] if r['status'] == 'settled'}
                if not labels.issubset(settled): raise RuntimeError('Predecessor allocations must all settle first')
            jobs = stage_jobs(manifest, a.stage, a.output, provenance)
            atomic(a.output / (a.stage + '_stage_plan.json'), jobs)
            def submit(job):
                return command(['sbatch', '--hold', '--parsable', '--no-requeue', '--export=NIL',
                    '--account=perun2601449', '--qos=perun2601449', '--partition=gpu_short', '--nodes=1', '--ntasks=1',
                    '--gres=gpu:1', '--cpus-per-task=4', '--mem=64G', '--time=' + str(job['seconds'] // 60),
                    '--job-name=dp-confirm-' + a.stage,
                    '--output=' + str(a.output / '%x_%j.out'), '--error=' + str(a.output / '%x_%j.err'),
                    str(a.root / 'test/scripts/120_confirmatory_worker.sbatch'), str(a.root), str(a.manifest), str(a.freeze),
                    str(a.authorization), str(a.output), job['stage'], job['label']])
            ids = submit_batch(ledger, jobs, submit, ready_to_release.append)
            if a.stage == 'shared': ready_to_release = ids[:1]
            atomic(a.output / (a.stage + '_submitted.json'), dict(job_ids=ids, status='HELD_READY_FOR_RELEASE',
                   canary_only=a.stage == 'shared', test_evaluated=False))
        elif a.action == 'release-shared':
            first = load_task(a.output / 'shared/r0_s00')
            expected = stage_jobs(manifest, 'shared', a.output, provenance)
            if first['status'] != 'complete' or first['spec']['job'] != expected[0]['job'] or first['spec']['provenance'] != provenance:
                raise RuntimeError('Predeclared first shared task must complete and match source provenance')
            if digest(first['result']['checkpoint_path']) != first['result']['checkpoint_sha256']:
                raise ValueError('First shared checkpoint changed')
            first_allocation = next(r for r in ledger.state['allocations'] if r['label'] == 'shared:r0_s00')
            if first_allocation['status'] != 'settled': raise RuntimeError('Canary allocation not ended/settled')
            import re
            for job in expected[1:]:
                row = next(r for r in ledger.state['allocations'] if r['label'] == 'shared:' + job['label'])
                raw = command(['scontrol', 'show', 'job', '-o', row['job_id']])
                verify_user_display(raw, ledger.spec['identity']['user'])
                fields = dict(re.findall(r'(?:^|\s)(\w+)=([^\s]+)', raw))
                if fields.get('JobState') != 'PENDING' or fields.get('Reason') != 'JobHeldUser':
                    raise RuntimeError('Remaining shared jobs must still be held; inspect manually')
                ready_to_release.append(row['job_id'])
        elif a.action == 'seal':
            stage_jobs(manifest, 'final', a.output, provenance)
            searches = [read(a.output / 'search' / f"{s['method']}_r{s['repeat']}" / 'summary.json') for s in search_plan(manifest)]
            plan = final_plan(manifest, searches)
            for job in plan['physical_trainings']:
                row = next(r for r in ledger.state['allocations'] if r['label'] == 'final:' + job['id'])
                if row['status'] != 'settled': raise RuntimeError('Final allocation still active/unmeasured')
            records = {j['id']: load_task(a.output / 'final' / j['id']) for j in plan['physical_trainings']}
            for r in records.values():
                if r['spec']['provenance'] != provenance: raise ValueError('Final source freeze/approval differs')
                result = r['result']
                if digest(result['checkpoint_path']) != result['checkpoint_sha256']: raise ValueError('Final checkpoint changed')
            if ledger.report()['overrun_gpu_seconds']: raise RuntimeError('Physical budget overrun: benchmark not sealed')
            atomic(a.output / 'final_catalog.json', final_catalog(manifest, plan, records))
        atomic(a.output / 'physical_budget_report.json', ledger.report())
    # Do not hold the accounting lock while starting workers that need it.
    if ready_to_release: require_authorization(a.manifest, a.freeze, a.authorization)
    released = []
    for job_id in ready_to_release:
        command(['scontrol', 'release', job_id]); released.append(job_id)
        label = 'shared_remaining' if a.action == 'release-shared' else a.stage
        atomic(a.output / (label + '_release_progress.json'), dict(released_job_ids=released, all_job_ids=ready_to_release))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['submit', 'release-shared', 'status', 'seal'])
    for key in ('root', 'manifest', 'freeze', 'authorization', 'output'): p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--stage', choices=['shared', 'search', 'final'], default='shared')
    main(p.parse_args())
