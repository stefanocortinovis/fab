import functools as ft
from typing import Optional, Tuple, Union

import numpy as np
import scipy.optimize as optimize
import scipy.stats as stats

from ..models.gaussian import (
    BayesianGaussianModel,
    BetaPrimeGaussianModel,
    GaussianGaussianModel,
    LaplaceGaussianModel,
)


def fab_gaussian_ci(
    model: BayesianGaussianModel,
    y: Union[float, np.ndarray],  # [d] | []
    *,
    alpha: float = 0.05,
    coord: Optional[int] = None,
    xtol: float = np.finfo(float).tiny,
    rtol: float = 8.88179e-16,
    maxiter: int = 10000,
    return_aux: bool = False,
) -> np.ndarray:  # [d, 2] | [2]
    """Return 1-alpha FAB interval(s) for Gaussian observation(s) ``y``.

    ``model`` supplies the likelihood variance and prior; ``coord`` selects
    one coordinate. Return (lower, upper), or an array of endpoint pairs.
    ``xtol``, ``rtol`` and ``maxiter`` control the root searches. For a scalar
    model, ``return_aux`` returns ``(ci, (focal_point,))``.
    """
    if coord is None and isinstance(model.s2, np.ndarray) and model.s2.ndim > 0:
        y = np.broadcast_to(y, model.s2.shape)
        return np.array(
            [
                fab_gaussian_ci(
                    model._at(coord),
                    y,
                    alpha=alpha,
                    coord=coord,
                    xtol=xtol,
                    rtol=rtol,
                    maxiter=maxiter,
                )
                for coord in range(len(model.s2))
            ]
        )
    elif coord is not None:
        y = y[..., coord]
        model = model._at(coord)

    if alpha == 0.0:
        ci = (-np.inf, np.inf)
    elif alpha == 1.0:
        est = fab_gaussian_pointestimate(model, y)
        ci = (est, est)
    else:
        s2 = model.s2
        s = np.sqrt(s2)

        # invert the acceptance-region endpoints to obtain the interval bounds

        if isinstance(model, GaussianGaussianModel):
            t2 = model.t2

            def root(theta, upper=False):
                if upper:
                    z = np.clip(1 - alpha + stats.norm.cdf((y - theta) / s), None, 1)
                else:
                    z = np.clip(alpha - stats.norm.cdf((theta - y) / s), 0, None)

                q = stats.norm.ppf(z) if z <= 0.5 else -stats.norm.isf(z)
                return (y + s * q) / (1 + 2 * s2 / t2) - theta
        else:

            def root(theta, upper=False):
                w = optimal_w(
                    model, theta, alpha=alpha, xtol=xtol, rtol=rtol, maxiter=maxiter
                )
                if upper:
                    z = np.clip(1 - alpha * w, None, 1)
                else:
                    z = np.clip(alpha * (1 - w), 0, None)

                q = stats.norm.ppf(z) if z <= 0.5 else -stats.norm.isf(z)
                return y + s * q - theta

        def root_scalar(*args, **kwargs):
            return optimize.root_scalar(
                *args, xtol=xtol, rtol=rtol, maxiter=maxiter, **kwargs
            )

        # we know that thetaU > y + s * z_{1 - alpha} and ubroot is decreasing
        # then, we want a < b such that
        #   - a <  y + s * z_{1 - alpha} as close as possible with ubroot(a) >= 0
        #   - b > y + s * z_{1 - alpha} with ubroot(b) <= 0
        a = b = y + s * stats.norm.ppf(1 - alpha)
        ubroot = ft.partial(root, upper=True)
        while ubroot(a) < 0:
            a -= s * 1e-12
        while ubroot(b) > 0:
            b += s
        thetaU = root_scalar(ubroot, bracket=[a, b]).root

        # we know that thetaL < y + s * z_{alpha} and lbroot is decreasing
        # then, we want a < b such that
        #   - a <  y + s * z_{alpha} with ubroot(a) >= 0
        #   - b > y + s * z_{alpha} as close as possible with ubroot(b) <= 0
        a = b = y + s * stats.norm.ppf(alpha)
        lbroot = root
        while lbroot(a) < 0:
            a -= s
        while lbroot(b) > 0:
            # 1e-12 : x = 1: s
            b += s * 1e-12
        thetaL = root_scalar(lbroot, bracket=[a, b]).root

        ci = (thetaL, thetaU)

    if return_aux:
        return ci, (fab_gaussian_pointestimate(model, y),)
    return ci


@ft.partial(np.vectorize, excluded=(0,))
@ft.lru_cache(maxsize=None)
def optimal_w(
    model: BayesianGaussianModel,
    theta: float,
    *,
    alpha: float = 0.05,
    xtol: float = np.finfo(float).tiny,
    rtol: float = 8.88179e-16,
    maxiter: int = 10000,
    return_aux: bool = False,
) -> Union[float, Tuple[float, optimize.RootResults]]:
    """Return the optimal Gaussian FAB spending function w(theta).

    ``model`` defines the likelihood and prior; ``alpha`` is the significance
    level. The numerical options control the root search on [0, 1];
    ``return_aux`` also returns the root-finder diagnostics.
    """
    if theta > 0.0:
        res = optimal_w(
            model,
            -theta,
            alpha=alpha,
            xtol=xtol,
            rtol=rtol,
            maxiter=maxiter,
            return_aux=return_aux,
        )
        if return_aux:
            return 1 - res[0], res[1]
        return 1 - res

    if isinstance(model.s2, np.ndarray) and model.s2.ndim > 0:
        res = [
            optimal_w(
                model._at(i),
                theta,
                alpha=alpha,
                xtol=xtol,
                rtol=rtol,
                maxiter=maxiter,
                return_aux=return_aux,
            )
            for i in range(len(model.s2))
        ]
        if return_aux:
            ws, auxs = zip(*res)
            return np.array(list(ws)), list(auxs)
        return np.array(res)

    s2 = model.s2

    # TODO: generalise to multivariate
    if s2 != 1:
        if isinstance(model, GaussianGaussianModel) and model.t2 == model.s2:
            _model = GaussianGaussianModel(1, 1)
        elif isinstance(model, LaplaceGaussianModel) and model.b == np.sqrt(model.s2):
            _model = LaplaceGaussianModel(1, 1)
        elif isinstance(model, BetaPrimeGaussianModel) and model.l2 == model.s2:
            _model = BetaPrimeGaussianModel(1, model.a, model.b, 1)
        else:
            _model = None

        if _model:
            return optimal_w(
                _model,
                theta / np.sqrt(s2),
                alpha=alpha,
                xtol=xtol,
                rtol=rtol,
                maxiter=maxiter,
                return_aux=return_aux,
            )

    if isinstance(model, GaussianGaussianModel):
        t2 = model.t2
        z = 2 * np.sqrt(s2) * theta / t2

        def root(w):
            return stats.norm.ppf(alpha * w) - stats.norm.ppf(alpha * (1 - w)) - z
    else:

        def root(w):
            return model.root(w, theta, alpha)

    # equal likelihood ratios at the acceptance endpoints determine w
    w = optimize.root_scalar(
        root,
        bracket=(0.0, 1.0),
        method="brentq",
        xtol=xtol,
        rtol=rtol,
        maxiter=maxiter,
    )

    if return_aux:
        return w.root, w
    return w.root


def fab_gaussian_pointestimate(
    model: BayesianGaussianModel,
    y: np.ndarray,
) -> np.ndarray:
    """Return the Gaussian FAB focal point, E[theta | y], under ``model``."""
    return model.posterior_mean(y)
