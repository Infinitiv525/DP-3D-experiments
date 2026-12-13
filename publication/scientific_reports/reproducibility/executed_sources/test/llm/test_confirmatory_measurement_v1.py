"""CPU-only structural tests for the one-shot confirmatory measurement gate."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from confirmatory_measurement_gate_v1 import POLICY, RestrictedIndices, exclusive_claim


class ConfirmatoryMeasurementTests(unittest.TestCase):
    def test_physical_models_partition_exactly_once(self):
        models = list(range(POLICY["physical_models"]))
        groups = [models[group::POLICY["accuracy_groups"]]
                  for group in range(POLICY["accuracy_groups"])]
        self.assertTrue(all(len(group) == POLICY["models_per_accuracy_group"] for group in groups))
        flattened = [item for group in groups for item in group]
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(set(flattened), set(models))

    def test_restricted_indices_fail_closed(self):
        values = np.arange(10)
        wrapped = RestrictedIndices(values, [2, 5])
        self.assertEqual(wrapped[2], 2)
        with self.assertRaises(PermissionError):
            _ = wrapped[3]
        with self.assertRaises(PermissionError):
            _ = wrapped[slice(2, 3)]

    def test_claim_cannot_be_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "claim.json"
            exclusive_claim(path, {"stage": "test"})
            with self.assertRaises(FileExistsError):
                exclusive_claim(path, {"stage": "test"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
