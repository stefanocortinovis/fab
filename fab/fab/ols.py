from typing import List, Optional, Tuple, Union

import numpy as np

from ..models.gaussian import BayesianGaussianModel
from .gaussian import fab_gaussian_ci


def fab_ols_pointestimate(
    model: BayesianGaussianModel,
    X: np.ndarray,  # [n, d]
    y: np.ndarray,  # [n]
    *,
    s2: Optional[float] = None,
    prevec=None,  # [d] | [n, d]
    **kwargs,
) -> Union[
    Tuple[float, float],
    List[Tuple[float, float]],
]:
    n, p = X.shape

    XtX_inv = np.linalg.inv(X.T @ X)  # [d, d]
    beta_hat = XtX_inv @ X.T @ y  # [d]

    if s2 is None:
        residuals = y - X @ beta_hat
        s2 = np.sum(residuals**2) / (n - p)

    S_tilde = XtX_inv * s2  # [d, d]

    if prevec is None:
        # NOTE: marginal fab_gaussian_ci for entries of beta_hat
        s2_tilde = np.diag(S_tilde)  # [d]
        y = beta_hat
    else:
        s2_tilde = prevec @ S_tilde @ prevec.T  # [] | [n x n]
        y = prevec @ beta_hat  # [] | [n]

        if s2_tilde.ndim == 2:
            s2_tilde = np.diag(s2_tilde)

    model = model(s2=s2_tilde, **kwargs)

    return model.posterior_mean(y)


def fab_ols_ci(
    model: BayesianGaussianModel,
    X: np.ndarray,  # [n, d]
    y: np.ndarray,  # [n]
    *,
    s2: Optional[float] = None,
    prevec=None,  # [d] | [n, d]
    alpha: float = 0.05,
    xtol: float = np.finfo(float).tiny,
    rtol: float = 8.88179e-16,
    maxiter: int = 10000,
    return_aux: bool = False,
    **kwargs,
) -> Union[
    Tuple[float, float],
    List[Tuple[float, float]],
]:
    """Return marginal 1-alpha FAB intervals for a linear regression.

    ``X`` is the (n, p) design matrix, including any intercept, and ``y`` the
    response vector. ``model`` is a Gaussian model class; ``kwargs`` set its
    prior parameters. ``s2`` is the observation variance, estimated from
    residuals if omitted. ``prevec`` optionally projects the coefficients.
    With no projection, return a (p, 2) array; ``return_aux`` additionally
    returns ``(focal_points, coefficient_variances)``. Numerical options are
    passed to ``fab_gaussian_ci``.
    """
    n, p = X.shape

    XtX_inv = np.linalg.inv(X.T @ X)  # [d, d]
    beta_hat = XtX_inv @ X.T @ y  # [d]

    if s2 is None:
        residuals = y - X @ beta_hat
        s2 = np.sum(residuals**2) / (n - p)

    # var(beta_hat) = s2 (X'X)^(-1); its diagonal gives marginal variances
    S_tilde = XtX_inv * s2  # [d, d]

    if prevec is None:
        # NOTE: marginal fab_gaussian_ci for entries of beta_hat
        s2_tilde = np.diag(S_tilde)  # [d]
        y = beta_hat
    else:
        s2_tilde = prevec @ S_tilde @ prevec.T  # [] | [n x n]
        y = prevec @ beta_hat  # [] | [n]

        if s2_tilde.ndim == 2:
            s2_tilde = np.diag(s2_tilde)

    model = model(s2=s2_tilde, **kwargs)

    ci = fab_gaussian_ci(
        model,
        y,
        alpha=alpha,
        coord=None,
        xtol=xtol,
        rtol=rtol,
        maxiter=maxiter,
        return_aux=False,
    )
    if return_aux:
        return ci, (model.posterior_mean(y), s2_tilde)
    return ci
