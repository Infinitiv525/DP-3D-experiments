"""CPU-only confirmatory workflow checks with synthetic backend outputs."""
import copy
from pathlib import Path
import tempfile
import unittest

from confirmatory_protocol import read, shared_plan, search_plan, final_plan, identity
from confirmatory_workflow import fixed_task, run_search, final_catalog
from confirmatory_execution import stage_jobs
from test_confirmatory_protocol import synthetic_searches


MANIFEST = Path(__file__).resolve().parents[1] / 'config/flowbench_confirmatory_20261202.json'


class FakeBackend:
    def __init__(self): self.trained = []; self.proposed = []
    def train(self, job, config, folder, cap):
        self.trained.append(copy.deepcopy(job)); score = .5 if job['stage'] == 'shared' else .2
        return dict(status='complete', seconds=min(10, cap),
            measurement=dict(S=score, velocity_error=score, pressure_error=score, divergence=.1),
            checkpoint_path='SYNTHETIC', checkpoint_sha256='SYNTHETIC')
    def propose(self, method, feedback, folder, cap):
        self.proposed.append((method, copy.deepcopy(feedback)))
        return dict(status='complete', seconds=1,
            parameters=dict(learning_rate=.001, weight_decay=.001,
                            pressure_weight=1, divergence_weight=0))


class ConfirmatoryWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.manifest = read(MANIFEST)
        self.backend = FakeBackend()
        self.provenance = dict(freeze_sha256='SYNTHETIC', authorization_sha256='SYNTHETIC')

    def shared(self, repeat=0):
        return [fixed_task(self.manifest, job, self.root/'shared'/job['id'], self.backend,
                    self.provenance, 'process')
                for job in shared_plan(self.manifest) if job['repeat'] == repeat]

    def test_one_balanced_repeat_executes_three_plus_six_times_nine_trainings(self):
        records = self.shared(0)
        results = [run_search(self.manifest, method, 0, records,
                    self.root/'search'/f'{method}_r0', self.backend, self.provenance, 'process')
                   for method in self.manifest['methods']]
        self.assertEqual(len(self.backend.trained), 3 + 6 * 9)
        self.assertTrue(all(r['status'] == 'CONFIRMATORY_SEARCH_COMPLETE'
                            and len(r['trials']) == 12 for r in results))

    def test_stage_plan_contains45_shared_jobs(self):
        jobs = stage_jobs(self.manifest, 'shared', self.root, self.provenance)
        self.assertEqual(len(jobs), 45)
        self.assertEqual(len({j['label'] for j in jobs}), 45)

    def test_final_catalog_requires455_logical_references(self):
        plan = final_plan(self.manifest, synthetic_searches(self.manifest, all_manual=True))
        records = {job['id']: dict(status='complete',
            spec=dict(job=job, manifest_sha256=identity(self.manifest)), result=dict(synthetic=True))
            for job in plan['physical_trainings']}
        catalog = final_catalog(self.manifest, plan, records)
        self.assertEqual(catalog['reference_count'], 455)
        self.assertFalse(catalog['pilot_results_included'])


if __name__ == '__main__': unittest.main(verbosity=2)
