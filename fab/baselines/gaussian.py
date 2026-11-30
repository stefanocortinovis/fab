from typing import Tuple

import arviz as az
import numpy as np
import pymc as pm
import scipy.stats as stats

from ..models.gaussian import (
    BayesianGaussianModel,
    GaussianGaussianModel,
    HorseshoeGaussianModel,
    LaplaceGaussianModel,
)


def classical_gaussian_mean_ci(
    y: float,
    s2: float,
    *,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Return 1-alpha z-interval endpoints for Gaussian ``y`` with variance ``s2``."""
    l = np.sqrt(s2) * stats.norm.ppf(alpha / 2)
    return y + l, y - l


def classical_gaussian_mean_pointestimate(
    y: float,
) -> float:
    return y


def bayesian_gaussian_mean_ci(
    model: BayesianGaussianModel,
    y: float,
    *,
    alpha: float = 0.05,
    num_samples: int = 10000,
    tune: int = 1000,
    chains: int = 1,
    target_accept: float = 0.8,
) -> Tuple[float, float]:
    if isinstance(model, GaussianGaussianModel):
        s2 = model.s2
        t2 = model.t2

        s2_n = 1 / (1 / t2 + 1 / s2)
        m_n = s2_n * y / s2

        s_n = np.sqrt(s2_n)

        return (
            stats.norm.ppf(alpha / 2, loc=m_n, scale=s_n),
            stats.norm.ppf(1 - alpha / 2, loc=m_n, scale=s_n),
        )
    elif isinstance(model, LaplaceGaussianModel):
        prior_pm = lambda: pm.Laplace("theta", mu=0.0, b=model.b)
    elif isinstance(model, HorseshoeGaussianModel):

        def prior_pm():
            nu = pm.HalfCauchy("nu", beta=1.0)
            return pm.Normal("theta", mu=0.0, sigma=np.sqrt(model.s2) * nu)
    else:
        # TODO: implement for other BayesianGaussianModel
        raise NotImplementedError

    with pm.Model():
        theta = prior_pm()
        obs = pm.Normal("obs", mu=theta, sigma=np.sqrt(model.s2), observed=y)  # noqa: F841

        p_samples = pm.sample(
            draws=num_samples,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            nuts_sampler="nutpie",
            progressbar=False,
        )

    ci = az.hdi(p_samples, hdi_prob=1 - alpha)["theta"].data

    return ci[0], ci[1]


def bayesian_gaussian_mean_pointestimate(
    model: BayesianGaussianModel,
    y: float,
) -> float:
    return model.posterior_mean(y)
