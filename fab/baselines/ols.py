from typing import Optional, Tuple, Union

import arviz as az
import numpy as np
import pymc as pm
import scipy.linalg as la
import scipy.stats as stats

from ..models.gaussian import (
    BayesianGaussianModel,
    GaussianGaussianModel,
    HorseshoeGaussianModel,
    LaplaceGaussianModel,
)


def classical_ols_pointestimate(
    X: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    beta_hat, _ = np.linalg.lstsq(X, y, rcond=None)
    return beta_hat


def classical_ols_ci(
    X: np.ndarray,
    y: np.ndarray,
    *,
    s2: Optional[float] = None,
    alpha: float = 0.05,
    return_aux: bool = False,
) -> Union[
    np.ndarray,
    Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]],
]:
    """Return marginal 1-alpha z-intervals for design ``X`` and response ``y``.

    Include any intercept in ``X``. ``s2`` is the observation variance;
    if omitted, estimate it from residuals using n-p degrees of freedom.
    Return a (p, 2) array; ``return_aux`` also returns (OLS coefficients,
    coefficient variances).
    """
    n, p = X.shape

    XtX_inv = np.linalg.inv(X.T @ X)
    beta_hat = XtX_inv @ X.T @ y  # [d]

    if s2 is None:
        residuals = y - X @ beta_hat  # [n]
        s2 = np.sum(residuals**2) / (n - p)  # estimate of observation variance

    # var(beta_hat) = s2 (X'X)^(-1); its diagonal gives marginal variances
    S_tilde = XtX_inv * s2  # [d, d]
    s2_tilde = np.diag(S_tilde)  # [d]

    l = np.sqrt(s2_tilde) * stats.norm.ppf(alpha / 2)
    ci = np.stack(
        [
            beta_hat + l,
            beta_hat - l,
        ],
        axis=-1,
    )

    if return_aux:
        return ci, (beta_hat, s2_tilde)
    return ci


def bayesian_ols_ci(
    model: type[BayesianGaussianModel],
    X: np.ndarray,
    y: np.ndarray,
    *,
    s2: Optional[float] = None,
    alpha: float = 0.05,
    num_samples: int = 1000,
    tune: int = 500,
    chains: int = 1,
    target_accept: float = 0.8,
    return_aux: bool = False,
) -> Union[
    np.ndarray,
    Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]],
]:
    n, p = X.shape

    XtX = X.T @ X
    Xty = X.T @ y
    c, lower = la.cho_factor(XtX, lower=True, check_finite=False)
    beta_hat = la.cho_solve((c, lower), Xty, check_finite=False)  # [d]

    if s2 is None:
        residuals = y - X @ beta_hat  # [n]
        s2 = np.sum(residuals**2) / (n - p)  # Estimate of sigma

    XtX_inv = la.cho_solve((c, lower), np.eye(p), check_finite=False)  # [d, d]
    S_tilde = XtX_inv * s2  # [d, d]

    # Assume an independent prior with scale np.sqrt(s2_tilde)
    s2_tilde = np.diag(S_tilde)  # [d]

    if model is GaussianGaussianModel:
        S_n = np.linalg.inv(np.diag(1.0 / s2_tilde) + np.matmul(X.T, X) / s2)
        m_n = np.matmul(S_n, np.matmul(X.T, y) / s2)

        S_n_diag = np.diag(S_n)
        l = np.sqrt(S_n_diag) * stats.norm.ppf(alpha / 2)
        ci = np.stack(
            [
                m_n + l,
                m_n - l,
            ],
            axis=-1,
        )

        if return_aux:
            return ci, (m_n,)
        return ci

    elif model is LaplaceGaussianModel:
        prior_pm = lambda: pm.Laplace("beta", mu=0.0, b=np.sqrt(s2_tilde), dims=("d",))
    elif model is HorseshoeGaussianModel:

        def prior_pm():
            nu = pm.HalfCauchy("nu", beta=1.0)
            return pm.Normal("beta", mu=0.0, sigma=np.sqrt(s2_tilde) * nu, dims=("d",))
    else:
        # TODO: implement for other BayesianGaussianModel
        raise NotImplementedError

    coords = {"n": np.arange(n), "d": np.arange(p)}

    with pm.Model(coords=coords):
        X_ = pm.Data("X", X, dims=("n", "d"))
        y_ = pm.Data("y", y, dims=("n",))

        beta = prior_pm()
        m = pm.math.dot(X_, beta)
        pm.Normal("obs", mu=m, sigma=np.sqrt(s2), observed=y_)  # noqa: F841

        p_samples = pm.sample(
            draws=num_samples,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            nuts_sampler="nutpie",
            progressbar=False,
            cores=1,
        )

    ci = az.hdi(p_samples, hdi_prob=1 - alpha)["beta"].data

    if return_aux:
        est = p_samples["posterior"]["beta"].mean(dim=("chain", "draw")).data
        return ci, (est, p_samples)
    return ci


def bayesian_ols_aci(
    model: type[BayesianGaussianModel],
    X: np.ndarray,
    y: np.ndarray,
    *,
    s2: Optional[float] = None,
    alpha: float = 0.05,
    num_samples: int = 1000,
    tune: int = 500,
    chains: int = 1,
    target_accept: float = 0.8,
    return_aux: bool = False,
) -> Union[
    np.ndarray,
    Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]],
]:
    n, p = X.shape

    XtX = X.T @ X
    Xty = X.T @ y
    c, lower = la.cho_factor(XtX, lower=True, check_finite=False)
    beta_hat = la.cho_solve((c, lower), Xty, check_finite=False)  # [d]

    if s2 is None:
        residuals = y - X @ beta_hat  # [n]
        s2 = np.sum(residuals**2) / (n - p)  # Estimate of sigma

    XtX_inv = la.cho_solve((c, lower), np.eye(p), check_finite=False)  # [d, d]
    S_tilde = XtX_inv * s2  # [d, d]

    # Assume an independent prior with scale np.sqrt(s2_tilde)
    s2_tilde = np.diag(S_tilde)  # [d]

    if model is GaussianGaussianModel:
        S_n = np.linalg.inv(np.diag(1.0 / s2_tilde) + np.matmul(X.T, X) / s2)
        m_n = np.matmul(S_n, np.matmul(X.T, y) / s2)

        S_n_diag = np.diag(S_n)
        l = np.sqrt(S_n_diag) * stats.norm.ppf(alpha / 2)
        ci = np.stack(
            [
                m_n + l,
                m_n - l,
            ],
            axis=-1,
        )

        if return_aux:
            return ci, (m_n,)
        return ci

    elif model is LaplaceGaussianModel:
        prior_pm = lambda: pm.Laplace("beta", mu=0.0, b=np.sqrt(s2_tilde), dims=("d",))
    elif model is HorseshoeGaussianModel:

        def prior_pm():
            nu = pm.HalfCauchy("nu", beta=1.0)
            return pm.Normal("beta", mu=0.0, sigma=np.sqrt(s2_tilde) * nu, dims=("d",))
    else:
        # TODO: implement for other BayesianGaussianModel
        raise NotImplementedError

    coords = {"n": np.arange(n), "d": np.arange(p)}

    with pm.Model(coords=coords):
        X_ = pm.Data("X", X, dims=("n", "d"))
        y_ = pm.Data("y", y, dims=("n",))

        beta = prior_pm()
        m = pm.math.dot(X_, beta)
        pm.Normal("obs", mu=m, sigma=np.sqrt(s2), observed=y_)  # noqa: F841

        p_samples = pm.sample(
            draws=num_samples,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            nuts_sampler="nutpie",
            progressbar=False,
            cores=1,
        )

    ci = az.hdi(p_samples, hdi_prob=1 - alpha)["beta"].data

    if return_aux:
        est = p_samples["posterior"]["beta"].mean(dim=("chain", "draw")).data
        return ci, (est, p_samples)
    return ci
