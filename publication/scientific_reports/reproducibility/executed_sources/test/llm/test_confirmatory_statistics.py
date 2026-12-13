"""Synthetic regression checks for the locked confirmatory statistics."""
import unittest
import numpy as np

from confirmatory_statistics import primary_contrasts


class ConfirmatoryStatisticsTests(unittest.TestCase):
    def test_identical_methods_have_p_one_and_zero_interval(self):
        x = np.ones((6, 4, 15, 5), dtype=np.float64)
        result = primary_contrasts(x)
        self.assertTrue(all(r['mean_difference'] == 0 and r['raw_exact_two_sided_p'] == 1
                            and not r['significant_familywise_05'] for r in result['contrasts']))

    def test_constant_effect_is_exactly_significant(self):
        x = np.ones((6, 3, 15, 5), dtype=np.float64)
        x[2:] += .1
        result = primary_contrasts(x)
        self.assertTrue(all(r['mean_difference'] > 0 and r['bonferroni_adjusted_p'] < .05
                            and r['bootstrap_lower'] > 0 for r in result['contrasts']))
        self.assertEqual(result['exact_sign_assignments'], 32768)

    def test_pilot_shape_is_rejected(self):
        with self.assertRaises(ValueError): primary_contrasts(np.ones((6, 3, 3, 5)))

    def test_settings_are_frozen(self):
        x = np.ones((6, 3, 15, 5))
        with self.assertRaises(ValueError): primary_contrasts(x, replicates=9999)


if __name__ == '__main__': unittest.main(verbosity=2)
