import numpy as np
import scipy.special as sc


class GammaPoissonModel:
    """Poisson model with a Gamma prior on its mean: shape a, rate p/(1-p).

    ``a`` is positive and 0 < p < 1. Methods take count ``y`` and natural
    parameter eta = log(mean). ``posterior_mean`` returns E[eta | y];
    ``log_likelihood_ratio`` returns log m(y) - log f(y; eta).
    """

    def __init__(self, a: float, p: float) -> None:
        self.a = a
        self.p = p

    def likelihood(self, y: int, eta: float) -> float:
        return np.exp(self.log_likelihood(y, eta))

    def log_likelihood(self, y: int, eta: float) -> float:
        return -sc.gammaln(y + 1) + y * eta - np.exp(eta)

    def log_marginal_likelihood(self, y: int) -> float:
        a = self.a
        p = self.p

        return (
            sc.gammaln(a + y)
            - sc.gammaln(a)
            - sc.gammaln(y + 1)
            + sc.xlogy(a, p)
            + sc.xlog1py(y, -p)
        )

    def log_likelihood_ratio(self, y: int, eta: float) -> float:
        a = self.a
        p = self.p

        return (
            sc.gammaln(a + y)
            - sc.gammaln(a)
            + sc.xlogy(a, p)
            + sc.xlog1py(y, -p)
            - y * eta
            + np.exp(eta)
        )

    def posterior_mean(self, y: int) -> float:
        a = self.a
        p = self.p

        return sc.digamma(a + y) + np.log1p(-p)
