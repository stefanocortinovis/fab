from typing import Callable, Optional, Tuple, Union

import numpy as np
import scipy.optimize as optimize
import scipy.special as sc
from shapely import convex_hull
from shapely.geometry import MultiPoint, Point

from ..models.multinomial import DirichletMultinomialModel
from ..utils import generate_partitions


def fab_multinomial_cr(
    model: DirichletMultinomialModel,
    y: np.ndarray,
    *,
    alpha: float = 0.05,
    functional: Optional[Union[str, Tuple[Callable, Callable]]] = None,
    grid_size: int = 10000,
    return_aux: bool = False,
) -> Tuple[np.ndarray, Tuple[np.ndarray, float]]:
    """Return grid points of the 1-alpha FAB region for count vector ``y``.

    ``model`` supplies the count total and Dirichlet prior; ``grid_size`` is
    the target number of candidate probability vectors. ``functional``
    selects log odds relative to the last category (None), probabilities
    ('p'), or a callable on log odds. ``return_aux`` returns (region, focal_point).
    """
    n = model.n
    k = model.a.shape[-1]

    if isinstance(functional, str):
        if functional == "p":
            eta2theta = lambda eta: sc.softmax(eta, axis=-1)
        else:
            raise ValueError(f"Unknown functional: {functional}")
    elif functional is not None:
        eta2theta = functional
    else:
        eta2theta = lambda x: x

    p2eta = lambda p: np.nan_to_num(np.log(p) - np.log(p[..., [-1]]))

    # choose the simplex lattice resolution to approximate grid_size points
    def f(n, k, grid_size):
        return sc.gammaln(n + k) - sc.gammaln(k) - sc.gammaln(n + 1) - np.log(grid_size)

    a = b = 1
    assert f(a, k, grid_size) < 0
    while f(b, k, grid_size) < 0:
        b += 1

    n_grid = np.rint(
        optimize.root_scalar(lambda n: f(n, k, grid_size), bracket=(a, b)).root
    ).astype(int)
    p_grid = (
        np.fromiter(generate_partitions(n_grid, k), dtype=np.dtype((float, k))) / n_grid
    )
    eta_grid = p2eta(p_grid)

    y_point = Point(y)
    y_grid = np.fromiter(generate_partitions(n, k), dtype=np.dtype((int, k)))

    if return_aux:
        fab_est = fab_multinomial_pointestimate(model, y, functional=eta2theta)

    # NOTE: memory might grow too much here as the support size is
    #      (n + k - 1 choose k - 1) for the multinomial distribution
    fab_cr = []
    for eta in eta_grid:  # TODO: vectorize
        # order count vectors by marginal/likelihood ratio and collect mass 1-alpha
        log_likelihood_ratio = model.log_likelihood_ratio(y_grid, eta)
        indices_sorted = np.argsort(log_likelihood_ratio)
        y_grid_sorted = y_grid[indices_sorted]
        likelihood = model.likelihood(y_grid_sorted, eta)
        index_cutoff = np.nonzero(np.cumsum(likelihood) > 1 - alpha)[0][0]
        fab_acceptance_region = y_grid_sorted[: index_cutoff + 1]

        # invert acceptance regions by testing observed y against their convex hull
        hull = convex_hull(MultiPoint(fab_acceptance_region))
        if hull.intersects(y_point):
            fab_cr.append(eta)

    fab_cr = eta2theta(np.array(fab_cr))

    if return_aux:
        return fab_cr, fab_est
    return fab_cr


def fab_multinomial_pointestimate(
    model: DirichletMultinomialModel,
    y: np.ndarray,
    *,
    functional: Optional[Union[str, Callable]] = None,
) -> np.ndarray:
    """Return the multinomial FAB focal point for count vector ``y``.

    Under ``model``, compute posterior mean log odds relative to the last
    category. ``functional`` leaves them unchanged (None), maps them to
    probabilities ('p'), or applies a supplied callable.
    """
    if isinstance(functional, str):
        if functional == "p":
            eta2theta = lambda eta: sc.softmax(eta, axis=-1)
        else:
            raise ValueError(f"Unknown functional: {functional}")
    elif functional is not None:
        eta2theta = functional
    else:
        eta2theta = lambda x: x

    return eta2theta(model.posterior_mean(y))
