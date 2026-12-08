"""Bayes' theorem.

Standalone mathematical Python file, topic 125 of 200.

Hypotheses must exhaust the modeled possibilities.

Public operations are explicit and have no import-time execution. Numerical
results use the precision of the chosen mathematical library. Symbolic results
can retain conditions, unevaluated integrals, or exact algebraic quantities.
"""

import numpy as np
from scipy import special

# Hypotheses must exhaust the modeled possibilities.


def posterior(prior, likelihood):
    """Normalize prior times likelihood for mutually exclusive hypotheses."""
    prior, likelihood = np.asarray(prior, float), np.asarray(likelihood, float)
    if prior.ndim != 1 or prior.shape != likelihood.shape or prior.size == 0:
        raise ValueError("Use matching nonempty vectors")
    if np.any(prior < 0) or not np.isclose(prior.sum(), 1) or np.any(likelihood < 0):
        raise ValueError("Require normalized priors and nonnegative likelihoods")
    joint = prior * likelihood
    evidence = joint.sum()
    if not np.isfinite(evidence) or evidence <= 0:
        raise ValueError("Evidence must be finite and positive")
    return joint / evidence, evidence


def log_posterior(log_prior, log_likelihood):
    """Normalize in log space to handle very small likelihoods."""
    log_prior, log_likelihood = (
        np.asarray(log_prior, float),
        np.asarray(log_likelihood, float),
    )
    if log_prior.shape != log_likelihood.shape or log_prior.ndim != 1:
        raise ValueError("Log-probability vectors must match")
    joint = log_prior + log_likelihood
    log_evidence = special.logsumexp(joint)
    if not np.isfinite(log_evidence):
        raise ValueError("At least one hypothesis needs finite positive mass")
    return joint - log_evidence, float(log_evidence)


def update_many(prior, likelihood_rows):
    """Apply conditionally independent observations sequentially."""
    current = np.asarray(prior, float)
    history = []
    for row in likelihood_rows:
        current, evidence = posterior(current, row)
        history.append(
            {"posterior": current.copy(), "predictive_probability": evidence}
        )
    return current, history


def binary_update(prior, sensitivity, false_positive_rate):
    """Update a binary hypothesis after a positive observation."""
    if not all(0 <= value <= 1 for value in (prior, sensitivity, false_positive_rate)):
        raise ValueError("Inputs must be probabilities")
    values, evidence = posterior([prior, 1 - prior], [sensitivity, false_positive_rate])
    return float(values[0]), evidence


def posterior_odds(prior_odds, likelihood_ratio):
    """Multiply prior odds by the Bayes factor."""
    if prior_odds < 0 or likelihood_ratio < 0:
        raise ValueError("Odds and likelihood ratio must be nonnegative")
    return prior_odds * likelihood_ratio
