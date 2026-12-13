"""Locked primary statistics for the prospective 15-repeat extension.

The independent unit is a newly generated search repeat. Historical pilot
repeats are not accepted by this module. Geometry and final-seed scores are
averaged within repeat before the exact paired sign-flip tests are evaluated.
"""
import numpy as np

from confirmatory_protocol import METHODS, CONFIRMATORY_REPEATS


REPLICATES = 10000
BOOTSTRAP_SEED = 520001
MARGINAL_ALPHA = 0.05 / 4


def _sign_matrix(n):
    codes = np.arange(1 << n, dtype=np.uint32)[:, None]
    bits = (codes >> np.arange(n, dtype=np.uint32)[None, :]) & 1
    return bits.astype(np.float64) * 2.0 - 1.0


def primary_contrasts(scores, *, replicates=REPLICATES, seed=BOOTSTRAP_SEED):
    values = np.asarray(scores, dtype=np.float64)
    if (values.ndim != 4 or values.shape[0] != len(METHODS) or values.shape[1] < 2
            or values.shape[2:] != (CONFIRMATORY_REPEATS, 5)
            or not np.isfinite(values).all() or (values < 0).any()):
        raise ValueError('Complete finite nonnegative method6 x geometryG x confirmatory15 x final_seed5 scores required')
    if type(replicates) is not int or replicates != REPLICATES or seed != BOOTSTRAP_SEED:
        raise ValueError('Frozen confirmatory resampling settings required')

    differences = values[2:] - values[1:2]
    repeat_effects = differences.mean(axis=(1, 3))
    observed = repeat_effects.mean(axis=1)

    signs = _sign_matrix(CONFIRMATORY_REPEATS)
    null_means = signs @ repeat_effects.T / CONFIRMATORY_REPEATS
    raw_p = np.mean(np.abs(null_means) >= np.abs(observed)[None, :] - 1e-15, axis=0)
    adjusted_p = np.minimum(1.0, raw_p * 4.0)

    rng = np.random.default_rng(seed)
    boot = np.empty((replicates, 4), dtype=np.float64)
    for i in range(replicates):
        indices = rng.integers(0, CONFIRMATORY_REPEATS, size=CONFIRMATORY_REPEATS)
        boot[i] = repeat_effects[:, indices].mean(axis=1)
    intervals = np.quantile(boot, [MARGINAL_ALPHA / 2, 1 - MARGINAL_ALPHA / 2], axis=0, method='linear')

    rows = []
    for j, method in enumerate(METHODS[2:]):
        rows.append(dict(method=method, comparator='tpe', mean_difference=float(observed[j]),
            raw_exact_two_sided_p=float(raw_p[j]), bonferroni_adjusted_p=float(adjusted_p[j]),
            significant_familywise_05=bool(adjusted_p[j] < 0.05),
            direction='LLM_lower_error' if observed[j] < 0 else 'TPE_lower_error',
            bootstrap_lower=float(intervals[0, j]), bootstrap_upper=float(intervals[1, j]),
            paired_repeat_effects=repeat_effects[j].tolist()))
    return dict(status='CONFIRMATORY_PRIMARY_STATISTICS_COMPLETE',
        primary_unit='new_confirmatory_search_repeat', confirmatory_repeats=CONFIRMATORY_REPEATS,
        pilot_repeats_included=False, exact_sign_assignments=1 << CONFIRMATORY_REPEATS,
        familywise_alpha=0.05, comparisons=4, adjustment='Bonferroni',
        effect_interval='paired-repeat percentile bootstrap, nominal Bonferroni-adjusted 98.75%',
        bootstrap_replicates=replicates, bootstrap_seed=seed, contrasts=rows)
