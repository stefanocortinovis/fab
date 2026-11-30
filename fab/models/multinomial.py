import numpy as np
import scipy.special as sc


# TODO: is nan_to_num enough to handle them?
class DirichletMultinomialModel:
    """Multinomial model with count total ``n`` and Dirichlet shape vector ``a``.

    ``y`` is a category-count vector; eta[j] = log(p[j]/p[-1]), with the last
    entry zero. ``posterior_mean`` returns E[eta | y];
    ``log_likelihood_ratio`` returns log m(y) - log f(y; eta).
    """

    def __init__(self, n: int, a: np.ndarray) -> None:
        self.n = n
        self.a = np.asarray(a)  # [k]

    def likelihood(self, y: np.ndarray, eta: np.ndarray) -> float:
        return np.exp(self.log_likelihood(y, eta))

    def log_likelihood(self, y: np.ndarray, eta: np.ndarray) -> float:
        n = self.n

        return (
            sc.gammaln(n + 1)
            + np.sum(
                np.nan_to_num(y * eta) - sc.gammaln(y + 1),
                axis=-1,
            )
            - np.nan_to_num(n * sc.logsumexp(eta, axis=-1))
        )

    def log_marginal_likelihood(self, y: np.ndarray) -> float:
        n = self.n
        a = self.a  # [k]
        Sa = np.sum(a, axis=-1)

        return (sc.gammaln(n + 1) + sc.gammaln(Sa) - sc.gammaln(n + Sa)) + np.sum(
            -sc.gammaln(y + 1) - sc.gammaln(a) + sc.gammaln(a + y),
            axis=-1,
        )

    def log_likelihood_ratio(self, y: np.ndarray, eta: np.ndarray) -> float:
        n = self.n
        a = self.a  # [k]
        Sa = np.sum(a, axis=-1)

        return (
            (sc.gammaln(Sa) - sc.gammaln(n + Sa))
            + np.sum(
                -sc.gammaln(a) + sc.gammaln(a + y) - np.nan_to_num(eta * y),
                axis=-1,
            )
            + np.nan_to_num(n * sc.logsumexp(eta, axis=-1))
        )

    def posterior_mean(self, y: np.ndarray) -> np.ndarray:
        a = self.a  # [k]
        # Dirichlet log-moments give log odds relative to the last category
        return sc.digamma(a + y) - sc.digamma(a[..., [-1]] + y[..., [-1]])


class UniformMultinomialModel(DirichletMultinomialModel):
    """Dirichlet-multinomial model with a uniform prior on k category probabilities."""

    def __init__(self, n: int, k: int) -> None:
        super().__init__(n, np.ones(k))

    def log_marginal_likelihood(self, y: np.ndarray) -> float:
        n = self.n
        a = self.a  # [k]
        k = a.shape[-1]

        return sc.gammaln(n + 1) + sc.gammaln(k) - sc.gammaln(n + k)

    def log_likelihood_ratio(self, y: int, eta: float) -> float:
        n = self.n
        a = self.a  # [k]
        k = a.shape[-1]

        return (
            (sc.gammaln(k) - sc.gammaln(n + k))
            + np.sum(
                sc.gammaln(y + 1) - np.nan_to_num(eta * y),
                axis=-1,
            )
            + np.nan_to_num(n * sc.logsumexp(eta, axis=-1))
        )
