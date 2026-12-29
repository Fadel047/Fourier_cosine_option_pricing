"""COS pricing of European options (Fang & Oosterlee, 2008)."""

from operator import index

import numpy as np

from ._integrals import cosine_integrals


class FourierCosineMethod:
    """Price European options from a model's characteristic function.

    ``strike`` may be a scalar or a one-dimensional array.
    """

    def __init__(self, model, spot, strike, grid_size=512, call=True):
        if not (0 < spot < np.inf and np.all(np.isfinite(strike) & (np.asarray(strike) > 0))):
            raise ValueError("spot and strike must be positive and finite")
        if grid_size < 2:
            raise ValueError("grid_size must be at least 2")
        self.model = model
        self.spot = spot
        self.strike = strike
        self.grid_size = index(grid_size)
        self.call = call

    def price(self):
        """Return the option price, with the same shape as ``strike``."""
        strike = np.asarray(self.strike, dtype=float)
        a, b = self.model.truncation_range()
        u = np.arange(self.grid_size) * np.pi / (b - a)
        density = (self.model.characteristic_function(u) * np.exp(-1j * u * a)).real
        density[0] *= 0.5

        exercise = np.clip(np.log(strike / self.spot), a, b)[..., np.newaxis]
        asset, cash = cosine_integrals(u, a, a, exercise)
        discount = np.exp(-self.model.rate * self.model.maturity)
        put = discount * 2 / (b - a) * (strike * (cash @ density) - self.spot * (asset @ density))
        # The call payoff grows like exp(b), so parity is more accurate than
        # expanding it directly.
        return put + self.spot - strike * discount if self.call else put
