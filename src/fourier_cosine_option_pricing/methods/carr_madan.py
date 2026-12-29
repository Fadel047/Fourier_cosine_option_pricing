"""Carr-Madan pricing of European calls (Carr & Madan, 1999)."""

import numpy as np
from scipy.integrate import quad


class FourierCarrMadanMethod:
    """Price a European call with a damped Fourier integral.

    The damping factor ``alpha`` requires a finite moment E[S_T^(alpha + 1)].
    """

    def __init__(self, model, spot, strike, alpha=1.0):
        if not (spot > 0 and strike > 0 and alpha > 0):
            raise ValueError("spot, strike and alpha must be positive")
        self.model = model
        self.spot = spot
        self.strike = strike
        self.alpha = alpha

    def price(self):
        """Return the call price."""
        alpha = self.alpha
        log_moneyness = np.log(self.spot / self.strike)

        def integrand(v):
            transform = self.model.characteristic_function(v - 1j * (alpha + 1))
            denominator = (alpha + 1j * v) * (alpha + 1 + 1j * v)
            return (np.exp(1j * v * log_moneyness) * transform / denominator).real

        integral, _ = quad(integrand, 0, np.inf, limit=500)
        discount = np.exp(-self.model.rate * self.model.maturity)
        return discount * self.spot * np.exp(alpha * log_moneyness) * integral / np.pi
