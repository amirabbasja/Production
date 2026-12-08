"""Central limit theorem.

Standalone mathematical Python file, topic 152 of 200.

The classical approximation assumes independent identically distributed observations with finite nonzero variance.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
from scipy import stats

# The classical approximation assumes independent identically distributed observations
# with finite nonzero variance.


def standardized_mean(samples, population_mean, population_standard_deviation):
    """Return sqrt(n)*(sample_mean-mu)/sigma for each row of observations."""
    samples = np.asarray(samples, float)
    if samples.ndim != 2 or samples.shape[1] == 0 or population_standard_deviation <= 0:
        raise ValueError(
            "Use a nonempty row-sample matrix and positive population sigma"
        )
    return (
        np.sqrt(samples.shape[1])
        * (samples.mean(axis=1) - population_mean)
        / population_standard_deviation
    )


def simulate(sampler, sample_size=100, repetitions=1000, seed=None):
    """Generate sample means using sampler(rng,size)."""
    if sample_size < 1 or repetitions < 1:
        raise ValueError("Sample size and repetition count must be positive")
    rng = np.random.default_rng(seed)
    samples = np.asarray(sampler(rng, (repetitions, sample_size)), float)
    if samples.shape != (repetitions, sample_size):
        raise ValueError("The sampler returned an unexpected shape")
    return samples.mean(axis=1)


def normal_mean_interval(mean, standard_deviation, count, coverage=0.95):
    """Return an asymptotic interval using a supplied scale estimate."""
    if standard_deviation < 0 or count < 1 or not 0 < coverage < 1:
        raise ValueError("Invalid scale, sample size or coverage")
    radius = stats.norm.ppf((1 + coverage) / 2) * standard_deviation / np.sqrt(count)
    return mean - radius, mean + radius


def berry_esseen_bound(third_absolute_moment, standard_deviation, count):
    """Bound CDF approximation error using a conservative constant 0.56."""
    if third_absolute_moment < 0 or standard_deviation <= 0 or count < 1:
        raise ValueError("Require a finite third moment and positive scale/sample size")
    return min(
        1.0, 0.56 * third_absolute_moment / (standard_deviation**3 * np.sqrt(count))
    )


def mean_density(points, mean, standard_deviation, count):
    """Evaluate the CLT Gaussian approximation to a sample-mean density."""
    if standard_deviation <= 0 or count < 1:
        raise ValueError("Scale and sample size must be positive")
    return stats.norm.pdf(points, loc=mean, scale=standard_deviation / np.sqrt(count))
