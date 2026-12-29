"""Black-Scholes (geometric Brownian motion) model."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from ._validation import require_finite


@dataclass(frozen=True)
class BlackScholesModel:
    """Constant volatility ``sigma`` and continuously compounded ``rate``."""

    sigma: float
    rate: float
    maturity: float

    def __post_init__(self):
        require_finite(self)
        if not (self.sigma > 0 and self.maturity > 0):
            raise ValueError("sigma and maturity must be positive")

    def characteristic_function(self, u):
        """Return E[exp(iuR)] for the log return R = log(S_T / S_0)."""
        drift = (self.rate - 0.5 * self.sigma**2) * self.maturity
        return np.exp(1j * u * drift - 0.5 * self.sigma**2 * self.maturity * u**2)

    def truncation_range(self):
        """Return the log-return interval mean +/- 10 standard deviations."""
        mean = (self.rate - 0.5 * self.sigma**2) * self.maturity
        half_width = 10.0 * self.sigma * np.sqrt(self.maturity)
        return mean - half_width, mean + half_width

    def closed_form_price(self, spot, strike, call=True):
        """Return the Black-Scholes price of a European option."""
        sign = 1.0 if call else -1.0
        deviation = self.sigma * np.sqrt(self.maturity)
        d1 = (np.log(spot / strike) + self.rate * self.maturity) / deviation + 0.5 * deviation
        discounted_strike = strike * np.exp(-self.rate * self.maturity)
        return sign * (spot * ndtr(sign * d1) - discounted_strike * ndtr(sign * (d1 - deviation)))
