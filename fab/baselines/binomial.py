from typing import Tuple

import numpy as np
import scipy.stats as stats

from ..models.binomial import BetaBinomialModel


def classical_binomial_p_ci(
    y: int,
    n: int,
    *,
    alpha: float = 0.05,
    return_aux: bool = False,
) -> Tuple[float, float]:
    """Return 1-alpha Wald interval endpoints for ``y`` successes in ``n`` trials.

    ``return_aux`` also returns the estimated probability in a singleton tuple.
    """
    est = classical_binomial_p_pointestimate(y, n)
    l = stats.norm.ppf(alpha / 2) * np.sqrt(est * (1 - est) / n)

    ci = (est + l, est - l)

    if return_aux:
        return ci, (est,)
    return ci


def classical_binomial_p_pointestimate(
    y: int,
    n: int,
) -> float:
    """Return the estimated success probability y/n from ``n`` binomial trials."""
    return y / n


def bayesian_binomial_p_cr(
    model: BetaBinomialModel,
    y: int,
    *,
    alpha: float = 0.05,
    num_samples: float = 10000,
    return_aux: bool = False,
) -> np.ndarray:
    """Return the highest-density 1-alpha fraction of posterior probability draws.

    Given count ``y`` and Beta-binomial ``model``, draw ``num_samples`` values;
    return samples, not endpoints. ``return_aux`` adds the posterior mean in a tuple.
    """
    n = model.n
    a = model.a
    b = model.b

    a_n = a + y
    b_n = b + n - y

    posterior = stats.beta(a_n, b_n)
    p_samples = posterior.rvs(num_samples)
    p_samples_density = posterior.pdf(p_samples)
    sorted_indices = np.argsort(p_samples_density)
    cr = p_samples[sorted_indices[-int(num_samples * (1 - alpha)) :]]

    if return_aux:
        return cr, (bayesian_binomial_p_pointestimate(model, y),)
    return cr


def bayesian_binomial_p_pointestimate(
    model: BetaBinomialModel,
    y: int,
) -> float:
    """Return the posterior mean success probability for count ``y`` and ``model``."""
    n = model.n
    a = model.a
    b = model.b

    a_n = a + y
    b_n = b + n - y
    return a_n / (a_n + b_n)
