"""CPU-only protocol checks; synthetic values are not research results."""
import copy
from pathlib import Path
import tempfile
import unittest

from confirmatory_protocol import (read, save, digest, identity, validate_manifest,
    shared_plan, search_plan, winner, final_plan, training_seed, training_config,
    require_authorization, CONFIRMATORY_REPEATS, METHODS)


MANIFEST = Path(__file__).resolve().parents[1] / 'config/flowbench_confirmatory_20261202.json'


def synthetic_searches(manifest, all_manual=False):
    starts = shared_plan(manifest); records = []
    for number, spec in enumerate(search_plan(manifest)):
        trials = [dict(number=r['number'], seed=r['seed'], parameters=r['parameters'], status='complete',
                    S=.1 if all_manual and r['number'] == 0 else .4 + r['number'] * .01)
                  for r in starts if r['repeat'] == spec['repeat']]
        parameters = (dict(manifest['manual']) if all_manual else
            dict(learning_rate=.000101 + number * 1e-7, weight_decay=.0001,
                 pressure_weight=1, divergence_weight=0))
        trials += [dict(number=j, seed=training_seed(manifest, spec['repeat'], j), parameters=parameters,
                    status='complete', S=.2 if j == 3 else .9) for j in range(3, 12)]
        records.append(dict(method=spec['method'], repeat=spec['repeat'], phase='confirmatory_search',
            epochs=20, manifest_sha256=identity(manifest), test_evaluated=False, trials=trials,
            status='CONFIRMATORY_SEARCH_COMPLETE', stop_reason='attempt_cap',
            training_seconds_spent=7200, decision_seconds_spent=1900 if spec['method'] not in ('random', 'tpe') else 0))
    return records


class ConfirmatoryProtocolTests(unittest.TestCase):
    def setUp(self): self.manifest = read(MANIFEST)

    def test_locked_manifest(self):
        validate_manifest(self.manifest)
        self.assertEqual(len(self.manifest['search_repeat_seeds']), 15)
        self.assertTrue(self.manifest['pilot_results_excluded_from_primary'])

    def test_plans_have_45_shared_and90_searches(self):
        self.assertEqual(len(shared_plan(self.manifest)), 45)
        self.assertEqual(len(search_plan(self.manifest)), 90)
        for repeat in range(CONFIRMATORY_REPEATS):
            group = [r for r in search_plan(self.manifest) if r['repeat'] == repeat]
            self.assertEqual(len(group), len(METHODS))
            self.assertEqual(len({tuple(r['shared_ids']) for r in group}), 1)

    def test_seed_policy_is_unique_and_disjoint(self):
        seeds = {training_seed(self.manifest, r, j) for r in range(CONFIRMATORY_REPEATS) for j in range(12)}
        self.assertEqual(len(seeds), CONFIRMATORY_REPEATS * 12)
        self.assertFalse(seeds.intersection(self.manifest['final_training_seeds']))

    def test_final_plan_has455_references(self):
        plan = final_plan(self.manifest, synthetic_searches(self.manifest))
        self.assertEqual(plan['reference_count'], 455)
        self.assertEqual(sum(r['method'] == 'manual' for r in plan['references']), 5)

    def test_exact_duplicates_are_physically_deduplicated(self):
        plan = final_plan(self.manifest, synthetic_searches(self.manifest, all_manual=True))
        self.assertEqual(plan['physical_training_count'], 5)
        self.assertEqual(plan['saved_duplicate_trainings'], 450)
        self.assertTrue(all(len(t['references']) == 91 for t in plan['physical_trainings']))

    def test_training_config_marks_confirmatory_phase(self):
        config = training_config(self.manifest, shared_plan(self.manifest)[0])
        self.assertEqual(config['phase'], 'confirmatory_training')
        self.assertFalse(config['pilot_only'])

    def test_synthetic_authorization_identity(self):
        with tempfile.TemporaryDirectory(prefix='confirmatory-gate-', dir=Path(__file__).parent) as name:
            folder = Path(name); m = folder/'manifest.json'; f = folder/'freeze.json'; a = folder/'approval.json'
            manifest = copy.deepcopy(self.manifest); manifest['asset_integrity_policy'] = None
            save(m, manifest)
            save(f, dict(status='CONFIRMATORY_SOURCE_FREEZE_PASSED', manifest_file_sha256=digest(m), source_files={}))
            approval = dict(approved=True, manifest_file_sha256=digest(m), freeze_file_sha256=digest(f),
                gpu_hours_cap=250, confirmatory_primary_repeats=15,
                user_consent_reference='SYNTHETIC UNIT TEST ONLY')
            save(a, approval)
            self.assertEqual(require_authorization(m, f, a)[0], manifest)
            save(a, dict(approval, confirmatory_primary_repeats=14))
            with self.assertRaises(PermissionError): require_authorization(m, f, a)

    def test_historical_main_record_cannot_be_promoted(self):
        study = synthetic_searches(self.manifest)[0]
        study.update(status='MAIN_SEARCH_COMPLETE', phase='main_search')
        with self.assertRaises(ValueError): winner(self.manifest, study)


if __name__ == '__main__': unittest.main(verbosity=2)
