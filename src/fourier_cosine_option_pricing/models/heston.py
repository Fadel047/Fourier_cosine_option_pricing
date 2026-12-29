"""Heston stochastic-volatility model."""

from dataclasses import dataclass

import numpy as np
from scipy.special import log1p

from ._validation import require_finite


@dataclass(frozen=True)
class HestonModel:
    """Heston model, with variance dv = kappa (theta - v) dt + eta sqrt(v) dW.

    ``theta`` and ``v0`` are the long-run and initial variances, not volatilities.
    ``rho`` is the correlation between the asset and its variance.

    With 512 terms, COS prices for a spot of 100 are usually accurate to 1e-5. A large
    ``eta``, a long maturity or a strongly positive ``rho`` can raise the error to 1e-2,
    so use more terms in those cases.
    """

    kappa: float
    theta: float
    rho: float
    eta: float
    v0: float
    rate: float
    maturity: float

    def __post_init__(self):
        require_finite(self)
        if not (self.kappa > 0 and self.theta > 0 and self.eta > 0 and self.maturity > 0):
            raise ValueError("kappa, theta, eta and maturity must be positive")
        if not self.v0 >= 0:
            raise ValueError("v0 must be non-negative")
        if not -1 <= self.rho <= 1:
            raise ValueError("rho must be between -1 and 1")

    def characteristic_function(self, u):
        """Return E[exp(iuR)] for the log return R = log(S_T / S_0)."""
        beta = self.kappa - 1j * self.rho * self.eta * u
        d = np.sqrt(beta**2 + self.eta**2 * (u**2 + 1j * u))
        # (beta - d) / eta^2, rewritten to avoid cancellation for small u or eta.
        slope = -(u**2 + 1j * u) / (beta + d)
        g = self.eta**2 * slope / (beta + d)
        decay = np.exp(-d * self.maturity)
        # Unlike NumPy's, SciPy's complex log1p stays accurate near zero.
        log_term = log1p(g * (1 - decay) / (1 - g))
        return np.exp(
            1j * u * self.rate * self.maturity
            + self.v0 * slope * (1 - decay) / (1 - g * decay)
            + self.kappa * self.theta * (slope * self.maturity - 2 * log_term / self.eta**2)
        )

    def cumulants(self):
        """Return the exact mean and variance of the log return."""
        kappa, theta, eta, v0, maturity = self.kappa, self.theta, self.eta, self.v0, self.maturity
        decay = np.exp(-kappa * maturity)
        annuity = (1 - decay) / kappa

        # With I the integrated variance and M the integral of sqrt(v) against
        # the asset's Brownian motion, R = rate * T - I / 2 + M.
        mean_i = theta * maturity + (v0 - theta) * annuity
        covariance = (self.rho * eta / kappa) * (
            theta * (maturity - annuity) + (v0 - theta) * (annuity - maturity * decay)
        )
        variance_i = (eta / kappa) ** 2 * (
            v0 * (annuity * (1 + decay) - 2 * maturity * decay)
            + theta * (maturity * (1 + 2 * decay) - 0.5 * annuity * (5 + decay))
        )
        return self.rate * maturity - 0.5 * mean_i, mean_i - covariance + 0.25 * variance_i

    def truncation_range(self):
        """Return the log-return interval mean +/- 24 standard deviations.

        The interval is wider than for Black-Scholes because Heston tails are
        only exponentially decaying.
        """
        mean, variance = self.cumulants()
        half_width = 24.0 * np.sqrt(variance)
        return mean - half_width, mean + half_width
