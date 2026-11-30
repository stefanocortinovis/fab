from typing import Callable, Optional, Tuple, Union

import numpy as np
import scipy.special as sc

from ..models.binomial import BetaBinomialModel


def fab_binomial_cr(
    model: BetaBinomialModel,
    y: int,
    *,
    alpha: float = 0.05,
    functional: Optional[Union[str, Tuple[Callable, Callable]]] = None,
    grid_size: int = 1000,
    return_aux: bool = False,
) -> Tuple[np.ndarray, Tuple[np.ndarray, float]]:
    """Return accepted grid points of the 1-alpha FAB region for count ``y``.

    ``model`` supplies the number of trials and Beta prior; ``grid_size`` is
    the number of candidate probabilities. ``functional`` selects log odds
    (None), probability ('p'), expected count ('mean'), or a callable mapping
    log odds. ``return_aux`` returns ``(region, focal_point)``.
    """
    n = model.n

    if isinstance(functional, str):
        if functional == "p":
            eta2theta = lambda eta: sc.expit(eta)
        elif functional == "mean":
            eta2theta = lambda eta: n * sc.expit(eta)
        else:
            raise ValueError(f"Unknown functional: {functional}")
    elif functional is not None:
        eta2theta = functional
    else:
        eta2theta = lambda x: x

    p2eta = lambda p: sc.logit(p)

    p_grid = np.linspace(0.0, 1.0, num=grid_size)
    eta_grid = p2eta(p_grid)
    y_grid = np.arange(n + 1)

    if return_aux:
        fab_est = fab_binomial_pointestimate(model, y, functional=eta2theta)

    # TODO: we might be doing more operations than needed below
    fab_cr = []
    for eta in eta_grid:  # TODO: vectorize
        # order counts by marginal/likelihood ratio and accumulate mass 1-alpha
        log_likelihood_ratio = model.log_likelihood_ratio(y_grid, eta)
        indices_sorted = np.argsort(log_likelihood_ratio)
        y_grid_sorted = y_grid[indices_sorted]
        likelihood = model.likelihood(y_grid_sorted, eta)
        index_cutoff = np.nonzero(np.cumsum(likelihood) > 1 - alpha)[0][0]
        fab_acceptance_region = y_grid_sorted[: index_cutoff + 1]
        y_left, y_right = np.min(fab_acceptance_region), np.max(fab_acceptance_region)
        # invert the acceptance region: retain parameters accepting observed y
        if (y >= y_left) and (y <= y_right):
            fab_cr.append(eta)

    fab_cr = eta2theta(np.array(fab_cr))

    if return_aux:
        return fab_cr, fab_est
    return fab_cr


def fab_binomial_pointestimate(
    model: BetaBinomialModel,
    y: int,
    *,
    functional: Optional[Union[str, Callable]] = None,
) -> np.ndarray:
    """Return the binomial FAB focal point for count ``y`` under ``model``.

    Transform E[log odds | y] using ``functional``: None for log odds, 'p'
    for probability, 'mean' for expected count, or a callable on log odds.
    """
    if isinstance(functional, str):
        if functional == "p":
            eta2theta = lambda eta: sc.expit(eta)
        elif functional == "mean":
            n = model.n
            eta2theta = lambda eta: n * sc.expit(eta)
        else:
            raise ValueError(f"Unknown functional: {functional}")
    elif functional is not None:
        eta2theta = functional
    else:
        eta2theta = lambda x: x

    return eta2theta(model.posterior_mean(y))
