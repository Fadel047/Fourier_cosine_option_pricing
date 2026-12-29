"""Lewis pricing of European calls (Lewis, 2001)."""

import numpy as np
from scipy.integrate import quad


class FourierLewisMethod:
    """Price a European call with a single Fourier integral.

    This is an independent check of the COS method. Unlike the Carr-Madan formula,
    it has no damping factor and only needs moments of order 0 to 1, which are
    always finite.
    """

    def __init__(self, model, spot, strike):
        if not (0 < spot < np.inf and 0 < strike < np.inf):
            raise ValueError("spot and strike must be positive and finite")
        self.model = model
        self.spot = spot
        self.strike = strike

    def price(self):
        """Return the call price."""
        log_moneyness = np.log(self.spot / self.strike)

        def integrand(v):
            transform = self.model.characteristic_function(v - 0.5j)
            return (np.exp(1j * v * log_moneyness) * transform).real / (v**2 + 0.25)

        integral, _ = quad(integrand, 0, np.inf, limit=500)
        discount = np.exp(-self.model.rate * self.model.maturity)
        return self.spot - np.sqrt(self.spot * self.strike) * discount * integral / np.pi
