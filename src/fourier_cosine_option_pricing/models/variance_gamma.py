"""Variance Gamma model."""

from dataclasses import dataclass

import numpy as np
from scipy.special import log1p

from ._validation import require_finite


@dataclass(frozen=True)
class VarianceGammaModel:
    """Brownian motion with drift ``theta`` and volatility ``sigma`` on a Gamma clock.

    ``nu`` is the variance rate of the clock. It controls the kurtosis, while the
    sign of ``theta`` controls the skew. Black-Scholes is the limit of a small ``nu``.

    The density is peaked when the maturity, or the time between two monitoring or
    exercise dates, is short compared with ``nu``. COS prices then need more terms.
    """

    sigma: float
    theta: float
    nu: float
    rate: float
    maturity: float

    def __post_init__(self):
        require_finite(self)
        if not (self.sigma > 0 and self.nu > 0 and self.maturity > 0):
            raise ValueError("sigma, nu and maturity must be positive")
        if not self.nu * (self.theta + 0.5 * self.sigma**2) < 1:
            raise ValueError("nu * (theta + sigma^2 / 2) must be below 1 for a finite forward")

    def _drift(self):
        """Return the drift that makes the discounted asset a martingale."""
        return self.rate + np.log1p(-self.nu * (self.theta + 0.5 * self.sigma**2)) / self.nu

    def characteristic_function(self, u):
        """Return E[exp(iuR)] for the log return R = log(S_T / S_0)."""
        clock = log1p(self.nu * (0.5 * self.sigma**2 * u**2 - 1j * self.theta * u)) / self.nu
        return np.exp(self.maturity * (1j * u * self._drift() - clock))

    def truncation_range(self):
        """Return mean +/- 10 sqrt(c2 + sqrt(c4)), where c4 accounts for the fat tails."""
        variance, skew = self.sigma**2, self.nu * self.theta**2
        mean = (self._drift() + self.theta) * self.maturity
        c2 = (variance + skew) * self.maturity
        c4 = 3 * self.nu * (variance**2 + 4 * variance * skew + 2 * skew**2) * self.maturity
        half_width = 10.0 * np.sqrt(c2 + np.sqrt(c4))
        return mean - half_width, mean + half_width
