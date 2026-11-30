import numpy as np
import scipy.stats as stats

from ..models.multinomial import DirichletMultinomialModel

# TODO: which classical CI/CR to use?


def classical_multinomial_p_pointestimate(
    n: int,
    y: np.ndarray,
) -> np.ndarray:
    """Return estimated category probabilities y/n from counts ``y`` totaling ``n``."""
    return y / n


def bayesian_multinomial_p_pointestimate(
    model: DirichletMultinomialModel,
    y: np.ndarray,
) -> np.ndarray:
    """Return posterior mean category probabilities for counts ``y`` and ``model``."""
    a = model.a

    a_n = a + y
    return a_n / np.sum(a_n, axis=-1, keepdims=True)


def bayesian_multinomial_p_cr(
    model: DirichletMultinomialModel,
    y: np.ndarray,
    *,
    alpha: float = 0.05,
    num_samples: int = 10000,
    return_aux: bool = False,
) -> np.ndarray:
    a = model.a

    a_n = a + y

    posterior = stats.dirichlet(a_n)
    p_samples = posterior.rvs(num_samples)
    p_samples_density = posterior.pdf(p_samples)
    sorted_indices = np.argsort(p_samples_density)
    cr = p_samples[sorted_indices[-int(num_samples * (1 - alpha)) :]]

    if return_aux:
        return cr, (bayesian_multinomial_p_pointestimate(model, y),)
    return cr
