"""Hypergeometric probability mass function.

Standalone mathematical Python file, topic 132 of 200.

Sampling without replacement from a finite population.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
from scipy import stats

# Sampling without replacement from a finite population.


class Distribution:
    """Probability evaluation, sampling, moments and tail calculations."""

    def __init__(self, population, successes, draws):
        if (
            any(int(v) != v for v in (population, successes, draws))
            or population < 1
            or not 0 <= successes <= population
            or not 0 <= draws <= population
        ):
            raise ValueError("Parameters violate this distribution's domain")
        if not np.all(np.isfinite([population, successes, draws])):
            raise ValueError("Distribution parameters must be finite")
        self.law = stats.hypergeom(population, successes, draws)

    def probability(self, x):
        """Return the probability mass at x."""
        return self.law.pmf(x)

    def log_probability(self, x):
        """Compute log probabilities directly to reduce underflow."""
        return self.law.logpmf(x)

    def cumulative(self, x):
        """Return P(X <= x)."""
        return self.law.cdf(x)

    def survival(self, x):
        """Return P(X > x) using the stable survival implementation."""
        return self.law.sf(x)

    def log_survival(self, x):
        """Compute log tail probabilities without subtracting from one."""
        return self.law.logsf(x)

    def quantile(self, probability):
        """Return inverse CDF values for probabilities in [0,1]."""
        probability = np.asarray(probability, float)
        if np.any(~np.isfinite(probability)) or np.any(
            (probability < 0) | (probability > 1)
        ):
            raise ValueError("Probabilities must belong to [0,1]")
        return self.law.ppf(probability)

    def interval_probability(self, lower, upper):
        """Return P(lower < X <= upper), including discrete endpoint conventions."""
        if np.any(np.asarray(lower) > np.asarray(upper)):
            raise ValueError("lower must not exceed upper")
        # Use the survival difference in the upper tail to avoid cancellation.
        cdf_lower, cdf_upper = self.law.cdf(lower), self.law.cdf(upper)
        return np.where(
            cdf_lower > 0.5,
            self.law.sf(lower) - self.law.sf(upper),
            cdf_upper - cdf_lower,
        )

    def sample(self, count=1000, seed=None):
        """Draw reproducible observations using a caller-controlled seed."""
        if not isinstance(count, int) or count < 0:
            raise ValueError("count must be a nonnegative integer")
        return self.law.rvs(size=count, random_state=np.random.default_rng(seed))

    def summary(self):
        """Report moments; undefined moments intentionally remain NaN or infinity."""
        mean, variance, skewness, kurtosis = self.law.stats(moments="mvsk")
        return {
            "mean": float(mean),
            "variance": float(variance),
            "skewness": float(skewness),
            "excess_kurtosis": float(kurtosis),
            "median": float(self.law.median()),
        }

    def central_interval(self, coverage=0.95):
        """Return an equal-tail interval, which need not be shortest."""
        if not 0 < coverage < 1:
            raise ValueError("coverage must be strictly between zero and one")
        tail = (1 - coverage) / 2
        return self.quantile(tail), self.quantile(1 - tail)

    def log_likelihood(self, observations):
        """Sum independent-observation log masses."""
        return float(np.sum(self.log_probability(np.asarray(observations))))

    def entropy(self):
        """Return discrete entropy in natural-log units."""
        return float(self.law.entropy())

    def moment(self, order):
        """Return a noncentral moment when the defining expectation exists."""
        if not isinstance(order, int) or order < 0:
            raise ValueError("Moment order must be a nonnegative integer")
        return float(self.law.moment(order))
