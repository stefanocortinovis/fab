from typing import Tuple

import numpy as np
import scipy.stats as stats

from ..models.poisson import GammaPoissonModel


def classical_poisson_mean_ci(
    y: int,
    *,
    alpha: float = 0.05,
    return_aux: bool = False,
) -> Tuple[Tuple[float, float], Tuple[Tuple[float, float], float]]:
    """Return chi-square 1-alpha interval endpoints for the Poisson mean given ``y``."""
    ci = (
        stats.chi2.ppf(alpha / 2, df=2 * y) / 2 if y > 0 else 0,
        stats.chi2.ppf(1 - alpha / 2, df=2 * (y + 1)) / 2,
    )

    if return_aux:
        return ci, (classical_poisson_mean_pointestimate(y),)
    return ci


def classical_poisson_mean_pointestimate(y: int) -> float:
    return y


def bayesian_poisson_mean_ci(
    model: GammaPoissonModel,
    y: int,
    *,
    alpha: float = 0.05,
    num_samples: int = 10000,
    return_aux: bool = False,
) -> np.ndarray:
    """Return the highest-density 1-alpha fraction of draws of the Poisson mean.

    Given count ``y`` and Gamma-Poisson ``model``, draw ``num_samples`` values;
    return samples, not endpoints. ``return_aux`` adds the posterior mean in a tuple.
    """
    a = model.a
    p = model.p
    b = p / (1 - p)

    a_n = a + y
    b_n = b + 1

    posterior = stats.gamma(a_n, scale=1 / b_n)
    mean_samples = posterior.rvs(num_samples)
    mean_samples_density = posterior.pdf(mean_samples)
    sorted_indices = np.argsort(mean_samples_density)
    cr = mean_samples[sorted_indices[-int(num_samples * (1 - alpha)) :]]

    if return_aux:
        return cr, (bayesian_poisson_mean_pointestimate(model, y),)
    return cr


def bayesian_poisson_mean_pointestimate(
    model: GammaPoissonModel,
    y: int,
) -> float:
    """Return the posterior mean of the Poisson mean for count ``y`` and ``model``."""
    a = model.a
    p = model.p
    b = p / (1 - p)

    a_n = a + y
    b_n = b + 1

    return a_n / b_n
