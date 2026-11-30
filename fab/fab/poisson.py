from typing import Callable, Optional, Tuple, Union

import numpy as np
import scipy.optimize as optimize

from ..baselines.poisson import classical_poisson_mean_ci
from ..models.poisson import GammaPoissonModel


def fab_poisson_cr(
    model: GammaPoissonModel,
    y: int,
    *,
    alpha: float = 0.05,
    functional: Optional[Union[str, Tuple[Callable, Callable]]] = None,
    grid_size: int = 1000,
    grid_limit: int = 1000,
    grid_radius: int = 3,
    max_refinements: int = 10,
    return_aux: bool = False,
) -> Tuple[np.ndarray, Tuple[np.ndarray, float]]:
    """Return grid points of the 1-alpha Poisson FAB region for count ``y``.

    ``model`` supplies the Gamma prior. ``functional`` selects log mean
    (None), mean ('mean'), or a callable on log mean. ``grid_size`` and
    ``grid_radius`` set the initial search; ``grid_limit`` caps refinement grids and
    ``max_refinements`` caps expansions. ``return_aux`` returns (region, focal_point).
    """
    if isinstance(functional, str):
        if functional == "mean":
            eta2theta = lambda eta: np.exp(eta)
        else:
            raise ValueError(f"Unknown functional: {functional}")
    elif functional is not None:
        eta2theta = functional
    else:
        eta2theta = lambda x: x

    mean2eta = lambda theta: np.log(theta)

    fab_mean_est = fab_poisson_pointestimate(model, y, functional="mean")
    baseline_ci = classical_poisson_mean_ci(fab_mean_est, alpha=alpha)
    grid_center = (baseline_ci[-1] + baseline_ci[0]) / 2
    grid_radius = grid_radius * (baseline_ci[-1] - baseline_ci[0]) / 2
    mean_grid = np.linspace(
        np.clip(grid_center - grid_radius, np.finfo(float).eps, None),
        grid_center + grid_radius,
        num=grid_size,
    )
    eta_grid = mean2eta(mean_grid)
    eta_min = mean2eta(np.finfo(float).eps)

    if return_aux:
        fab_est = fab_poisson_pointestimate(model, y, functional=eta2theta)

    def grad_log_likelihood_ratio(y, eta):
        return model.posterior_mean(y) - eta

    refinements = 0

    while True:
        if refinements > max_refinements:
            raise ValueError("Maximum number of grid refinements reached")

        fab_cr = []
        for eta in eta_grid:  # TODO: vectorize
            # locate the minimum marginal/likelihood ratio before ordering counts
            if grad_log_likelihood_ratio(0, eta) > 0:
                y_min = 0
            else:
                b = 0
                while grad_log_likelihood_ratio(b, eta) < 0:
                    b += 1
                y_min = optimize.root_scalar(
                    lambda y: grad_log_likelihood_ratio(y, eta),
                    bracket=(0, b),
                    method="brentq",
                ).root
                y_min = np.rint(y_min)

            if y == y_min:
                fab_cr.append(eta)
            else:
                fab_acceptance_region = [y_min, y_min]
                total_likelihood = model.likelihood(y_min, eta)

                llr_left = None
                llr_right = None

                # grow the acceptance region in increasing likelihood-ratio order
                while total_likelihood < 1 - alpha:
                    if llr_left is None:
                        left = fab_acceptance_region[0]
                        if left > 0:
                            proposal_left = left - 1
                            llr_left = model.log_likelihood_ratio(proposal_left, eta)
                        else:
                            llr_left = np.inf

                    if llr_right is None:
                        right = fab_acceptance_region[-1]
                        proposal_right = right + 1
                        llr_right = model.log_likelihood_ratio(proposal_right, eta)

                    if llr_right <= llr_left:
                        fab_acceptance_region.append(proposal_right)
                        total_likelihood += model.likelihood(proposal_right, eta)
                        llr_right = None
                    else:
                        fab_acceptance_region.insert(0, proposal_left)
                        total_likelihood += model.likelihood(proposal_left, eta)
                        llr_left = None

                    y_left, y_right = (
                        fab_acceptance_region[0],
                        fab_acceptance_region[-1],
                    )
                    if (y >= y_left) and (y <= y_right):
                        fab_cr.append(eta)
                        break

        # expand the search if the region is empty or reaches a grid boundary
        if (
            (len(fab_cr) == 0)
            or (fab_cr[0] == eta_grid[0] and fab_cr[0] != eta_min)
            or (fab_cr[-1] == eta_grid[-1])
        ):
            grid_radius = grid_radius * 2
            grid_size = np.clip(grid_size * 2, 0, grid_limit)
            mean_grid = np.linspace(
                np.clip(grid_center - grid_radius, np.finfo(float).eps, None),
                grid_center + grid_radius,
                num=grid_size,
            )
            eta_grid = mean2eta(mean_grid)
            refinements += 1
        else:
            break

    fab_cr = eta2theta(np.array(fab_cr))

    if return_aux:
        return fab_cr, fab_est
    return fab_cr


def fab_poisson_pointestimate(
    model: GammaPoissonModel,
    y: int,
    *,
    functional: Optional[Union[str, Callable]] = None,
) -> np.ndarray:
    """Return the Poisson FAB focal point for count ``y`` under ``model``.

    Transform E[log mean | y] using ``functional``: None for log mean,
    'mean' for mean, or a callable.
    """
    if isinstance(functional, str):
        if functional == "mean":
            eta2theta = lambda eta: np.exp(eta)
        else:
            raise ValueError(f"Unknown functional: {functional}")
    elif functional is not None:
        eta2theta = functional
    else:
        eta2theta = lambda x: x

    return eta2theta(model.posterior_mean(y))
