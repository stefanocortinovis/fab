import numpy as np
import scipy.special as sc


class BetaBinomialModel:
    """Binomial model with ``n`` trials and a Beta(a, b) prior on probability p.

    Methods take count ``y`` and natural parameter eta = log(p/(1-p)).
    ``posterior_mean`` returns E[eta | y];
    ``log_likelihood_ratio`` returns log m(y) - log f(y; eta).
    """

    def __init__(self, n: int, a: float, b: float) -> None:
        self.n = n
        self.a = a
        self.b = b

    def likelihood(self, y: int, eta: float) -> float:
        return np.exp(self.log_likelihood(y, eta))

    def log_likelihood(self, y: int, eta: float) -> float:
        n = self.n

        # TODO: can we avoid this special case?
        if eta == float("inf"):
            return np.where(y == n, 0, -np.inf)

        return (sc.gammaln(n + 1) - sc.gammaln(y + 1) - sc.gammaln(n - y + 1)) + (
            np.nan_to_num(y * eta) - n * np.log1p(np.exp(eta))
        )

    def log_marginal_likelihood(self, y: int) -> float:
        n = self.n
        a = self.a
        b = self.b
        return (
            sc.gammaln(n + 1)
            + sc.gammaln(a + b)
            + sc.gammaln(a + y)
            + sc.gammaln(b + n - y)
            - sc.gammaln(a)
            - sc.gammaln(b)
            - sc.gammaln(y + 1)
            - sc.gammaln(n - y + 1)
            - sc.gammaln(a + b + n)
        )

    def log_likelihood_ratio(self, y: int, eta: float) -> float:
        n = self.n
        a = self.a
        b = self.b

        # TODO: can we avoid this special case?
        if eta == float("inf"):
            return np.where(y == n, self.log_marginal_likelihood(y), np.inf)

        return (
            (
                sc.gammaln(a + b)
                + sc.gammaln(a + y)
                + sc.gammaln(b + n - y)
                - sc.gammaln(a)
                - sc.gammaln(b)
                - sc.gammaln(a + b + n)
            )
            - np.nan_to_num(y * eta)
            + n * np.log1p(np.exp(eta))
        )

    def posterior_mean(self, y: int) -> float:
        n = self.n
        a = self.a
        b = self.b
        return sc.digamma(a + y) - sc.digamma(b + n - y)


class UniformBinomialModel(BetaBinomialModel):
    """Beta-binomial model with a uniform prior on probability p (a = b = 1)."""

    def __init__(self, n: int) -> None:
        super().__init__(n, 1, 1)

    def log_marginal_likelihood(self, y: int) -> float:
        n = self.n
        return -np.log(n + 1)

    def log_likelihood_ratio(self, y: int, eta: float) -> float:
        n = self.n

        # TODO: can we avoid this special case?
        if eta == float("inf"):
            return np.where(y == n, self.log_marginal_likelihood(y), np.inf)

        return (
            sc.gammaln(1 + y)
            + sc.gammaln(1 + n - y)
            - sc.gammaln(2 + n)
            - np.nan_to_num(y * eta)
            + n * np.log1p(np.exp(eta))
        )
