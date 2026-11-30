from abc import ABC, abstractmethod
from typing import Optional, Self, Union

import numpy as np
import scipy.special as sc
import scipy.stats as stats

from ..utils import quad


# TODO: prior mean is assumed to be zero
# TODO: generalise to multivariate independent priors
class BayesianGaussianModel(ABC):
    """Gaussian observation model with variance ``s2`` and a prior centered at zero.

    Parameters may be scalars or arrays for independent coordinates;
    Methods take observations ``y``:
    ``prior_predictive`` returns the marginal density, ``prior_predictive_der``
    its derivative in y, and ``posterior_mean`` returns E[theta | y].
    """

    def __init__(
        self,
        s2: float,
    ) -> None:
        self.s2 = s2

    def _at(self, i: int) -> Self:
        kwargs = dict()
        for k in self.__init__.__code__.co_varnames[1:]:
            v = getattr(self, k)
            if isinstance(v, np.ndarray) and v.ndim > 0:
                kwargs[k] = v[..., i]
            else:
                kwargs[k] = v
        return type(self)(**kwargs)

    @abstractmethod
    def log_prior_predictive(
        self, y: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        raise NotImplementedError

    def prior_predictive(self, y: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return np.exp(self.log_prior_predictive(y))

    @abstractmethod
    def prior_predictive_der(
        self, y: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        raise NotImplementedError

    def likelihood(
        self, y: Union[float, np.ndarray], theta: float
    ) -> Union[float, np.ndarray]:
        return stats.norm.pdf(y, loc=theta, scale=np.sqrt(self.s2))

    def posterior_mean(self, y: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        # Tweedie's formula: E[theta | y] = y + s2 d/dy log m(y)
        return np.where(
            y == 0.0,
            0.0,
            y + self.s2 * self.prior_predictive_der(y) / self.prior_predictive(y),
        )

    def root(
        self,
        w: float,
        theta: float,
        alpha: float = 0.05,
    ) -> float:
        """Return the endpoint log-ratio difference whose zero determines w."""
        s2 = self.s2
        s = np.sqrt(s2)

        q_left = alpha * (1 - w)
        if q_left == 0.0:
            # z_left -> -inf
            left = np.finfo(float).max
        else:
            z_left = stats.norm.ppf(q_left)
            left = self.log_prior_predictive(theta - s * z_left) + (
                0.5 * np.square(z_left)
            )

        q_right = alpha * w
        if q_right == 0.0:
            # z_right -> inf
            right = np.finfo(float).max
        else:
            z_right = -stats.norm.ppf(q_right)
            right = self.log_prior_predictive(theta - s * z_right) + (
                0.5 * np.square(z_right)
            )

        return left - right


class GaussianGaussianModel(BayesianGaussianModel):
    """Gaussian prior with variance ``t2`` (default: observation variance ``s2``)."""

    def __init__(self, s2: float, t2: Optional[float] = None) -> None:
        if t2 is None:
            t2 = s2

        s2, t2 = np.broadcast_arrays(s2, t2)

        super().__init__(s2)
        self.t2 = t2

    def log_prior_predictive(
        self, y: Union[float, np.ndarray], theta: Optional[float] = None
    ) -> Union[float, np.ndarray]:
        return stats.norm.logpdf(y, scale=np.sqrt(self.s2 + self.t2))

    def prior_predictive(
        self,
        y: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        return stats.norm.pdf(y, scale=np.sqrt(self.s2 + self.t2))

    def prior_predictive_der(
        self, y: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        s2 = self.s2
        t2 = self.t2
        return -y / (s2 + t2) * self.prior_predictive(y)

    def posterior_mean(self, y: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        s2 = self.s2
        t2 = self.t2

        prec_y = 1 / s2
        prec_theta = 1 / t2

        return prec_y * y / (prec_y + prec_theta)

    def root(
        self,
        w: float,
        theta: float,
        alpha: float = 0.05,
    ) -> float:
        s2 = self.s2
        s = np.sqrt(s2)
        t2 = self.t2
        v2 = self.s2 + t2

        q_left = alpha * (1 - w)
        if q_left == 0.0:
            # z_left -> -inf
            left = np.finfo(float).max
        else:
            z_left = stats.norm.ppf(q_left)
            left = (
                -0.5
                * (np.square(theta) - 2 * theta * s * z_left - t2 * np.square(z_left))
                / v2
            )

        q_right = alpha * w
        if q_right == 0.0:
            # z_right -> inf
            right = np.finfo(float).max
        else:
            z_right = -stats.norm.ppf(q_right)
            right = (
                -0.5
                * (np.square(theta) - 2 * theta * s * z_right - t2 * np.square(z_right))
                / v2
            )

        return left - right


class LaplaceGaussianModel(BayesianGaussianModel):
    """Laplace prior with scale ``b`` (default: sqrt(s2)), centered at zero."""

    def __init__(
        self,
        s2: float,
        b: Optional[float] = None,
    ) -> None:
        if b is None:
            b = np.sqrt(s2)

        s2, b = np.broadcast_arrays(s2, b)

        super().__init__(s2)
        self.b = b

    def log_prior_predictive(
        self,
        y: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        s2 = self.s2
        s = np.sqrt(s2)
        b = self.b
        return (
            s2 / (2 * np.square(b))
            - np.log(2 * b)
            + np.logaddexp(
                y / b + stats.norm.logcdf(-y / s - s / b),
                -y / b + stats.norm.logcdf(y / s - s / b),
            )
        )

    def prior_predictive(
        self,
        y: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        s2 = self.s2
        s = np.sqrt(s2)
        b = self.b
        return (
            np.exp(s2 / (2 * np.square(b)))
            / (2 * b)
            * (
                np.exp(y / b) * stats.norm.cdf(-y / s - s / b)
                + np.exp(-y / b) * stats.norm.cdf(y / s - s / b)
            )
        )

    def prior_predictive_der(
        self,
        y: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        s2 = self.s2
        s = np.sqrt(s2)
        b = self.b
        b2 = np.square(b)
        return (
            np.exp(s2 / (2 * b2))
            / (2 * b2)
            * (
                np.exp(y / b) * stats.norm.cdf(-y / s - s / b)
                - np.exp(-y / b) * stats.norm.cdf(y / s - s / b)
            )
        )


class BetaPrimeGaussianModel(BayesianGaussianModel):
    """Gaussian model with a beta-prime mixture prior and positive shapes a, b.

    ``l2`` is a squared prior scale, defaulting to ``s2``. Closed-form marginal
    densities follow the paper's (a, b) convention. Observation and method
    conventions are inherited.
    """

    def __init__(
        self,
        s2: float,
        a: float,
        b: float,
        l2: Optional[float] = None,
    ) -> None:
        if l2 is None:
            l2 = s2

        s2, l2 = np.broadcast_arrays(s2, l2)

        super().__init__(s2)
        self.l2 = l2
        self.a = a
        self.b = b

    def _prior_t2(self, t2: float) -> float:
        # the paper's BP(a, b) reverses SciPy's shape ordering
        return stats.betaprime.pdf(t2, a=self.b, b=self.a)

    def log_prior_predictive(
        self,
        y: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        return np.log(self.prior_predictive(y))

    def prior_predictive(
        self,
        y: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        s2 = self.s2
        l2 = self.l2

        mask = s2 == l2
        res = np.empty_like(y)

        if mask.any():
            res[mask] = self._prior_predictive(y[mask], s2[mask])

        if not mask.all():
            res[~mask] = self._prior_predictive_scaled(y[~mask], s2[~mask])

        return res

    def _prior_predictive(
        self, y: Union[float, np.ndarray], s2: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        s2 = self.s2 if s2 is None else s2
        a = self.a
        b = self.b
        y2_scaled = np.square(y) / (2 * s2)
        # Kummer's hypergeometric form of the marginal density when l2 = s2
        return (
            sc.gamma(a + 0.5)
            * sc.gamma(a + b)
            / sc.gamma(a)
            / sc.gamma(a + b + 0.5)
            / np.sqrt(2 * np.pi * s2)
            * sc.hyp1f1(a + 0.5, a + b + 0.5, -y2_scaled)
        )

    def _prior_predictive_scaled(
        self, y: Union[float, np.ndarray], s2: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        s2 = self.s2 if s2 is None else s2
        l2 = self.l2

        # for unequal scales, integrate over the prior variance multiplier
        @np.vectorize
        def f(y, s2, l2):
            return quad(
                lambda t2: (
                    self._prior_t2(t2)
                    * stats.norm.pdf(y, loc=0.0, scale=np.sqrt(s2 + l2 * t2))
                ),
                0.0,
                np.inf,
                epsabs=1e-8,
                epsrel=1e-8,
            )[0]

        return f(y, s2, l2)

    def prior_predictive_der(
        self,
        y: Union[float, np.ndarray],
    ) -> Union[float, np.ndarray]:
        s2 = self.s2
        l2 = self.l2

        mask = s2 == l2
        res = np.empty_like(y)

        if mask.any():
            res[mask] = self._prior_predictive_der(y[mask], s2[mask])

        if not mask.all():
            res[~mask] = self._prior_predictive_der_scaled(y[~mask], s2[~mask])

        return res

    def _prior_predictive_der(
        self, y: Union[float, np.ndarray], s2: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        s2 = self.s2 if s2 is None else s2
        a = self.a
        b = self.b

        y2_scaled = np.square(y) / (2 * s2)
        return (
            -y
            / s2
            * (
                sc.gamma(a + 1.5)
                * sc.gamma(a + b)
                / sc.gamma(a)
                / sc.gamma(a + b + 1.5)
                / np.sqrt(2 * np.pi * s2)
                * sc.hyp1f1(a + 1.5, a + b + 1.5, -y2_scaled)
            )
        )

    def _prior_predictive_der_scaled(
        self, y: Union[float, np.ndarray], s2: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        s2 = self.s2 if s2 is None else s2
        l2 = self.l2

        @np.vectorize
        def f(y, s2, l2):
            return quad(
                lambda t2: (
                    self._prior_t2(t2)
                    * stats.norm.pdf(y, loc=0.0, scale=np.sqrt(s2 + l2 * t2))
                    * (-y / (s2 + l2 * t2))
                ),
                0.0,
                np.inf,
                epsabs=1e-8,
                epsrel=1e-8,
            )[0]

        return f(y, s2, l2)


class HorseshoeGaussianModel(BetaPrimeGaussianModel):
    """Horseshoe prior: the beta-prime mixture with (a, b) = (1/2, 1/2)."""

    def __init__(
        self,
        s2: float,
        l2: Optional[float] = None,
    ) -> None:
        super().__init__(s2, 0.5, 0.5, l2)

    def _prior_predictive(
        self, y: Union[float, np.ndarray], s2: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        s2 = self.s2 if s2 is None else s2
        # Dawson's integral gives the density; use its analytic limit at y = 0
        return np.where(
            y == 0.0,
            2.0 / np.pi / np.sqrt(2 * np.pi * s2),
            2
            * sc.dawsn(np.abs(y) / np.sqrt(2 * s2))
            / np.power(np.pi, 3 / 2)
            / np.abs(y),
        )


class GeneralisedParetoGaussianModel(BetaPrimeGaussianModel):
    """Generalised Pareto prior: beta-prime mixture with (a, b) = (1/2, 1)."""

    def __init__(
        self,
        s2: float,
        l2: Optional[float] = None,
    ) -> None:
        super().__init__(s2, 0.5, 1.0, l2)

    def _prior_predictive(
        self, y: Union[float, np.ndarray], s2: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        s2 = self.s2 if s2 is None else s2
        s = np.sqrt(s2)

        def f(y):
            y2 = np.square(y)
            y2_scaled = y2 / (2 * s2)
            return s * (1 - np.exp(-y2_scaled)) / (np.sqrt(2 * np.pi) * y2)

        return np.where(
            y == 0.0,
            1.0 / (2 * s * np.sqrt(2 * np.pi)),
            f(y),
        )

    def _prior_predictive_der(
        self, y: Union[float, np.ndarray], s2: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        s2 = self.s2 if s2 is None else s2

        def f(y):
            y2_scaled = np.square(y) / (2 * s2)

            def g(z):
                return 2 * (np.exp(z) * z - np.exp(z) + 1) / np.square(z)

            return -y / s2 * (g(-y2_scaled) / np.sqrt(2 * np.pi * s2) / 4)

        return np.where(
            y == 0.0,
            0.0,
            f(y),
        )


class OneHalfBetaPrimeGaussianModel(BetaPrimeGaussianModel):
    """Beta-prime Gaussian mixture with (a, b) = (1, 1/2)."""

    def __init__(
        self,
        s2: float,
        l2: Optional[float] = None,
    ) -> None:
        super().__init__(s2, 1.0, 0.5, l2)

    def _prior_predictive(
        self, y: Union[float, np.ndarray], s2: Optional[Union[float, np.ndarray]] = None
    ) -> Union[float, np.ndarray]:
        s2 = self.s2 if s2 is None else s2
        y2_scaled = np.square(y) / (4 * s2)

        # exponentially scaled Bessel functions avoid their exponential growth
        return (
            np.sqrt(np.pi / (2 * s2))
            / 4
            * (sc.ive(0, y2_scaled) - sc.ive(1, y2_scaled))
        )
