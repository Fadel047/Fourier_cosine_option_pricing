"""COS pricing of Bermudan options."""

import numpy as np
from scipy.optimize import brentq

from ._induction import BackwardInduction


class FourierCosineBermudanMethod:
    """Price a put that can be exercised at equally spaced dates.

    The last exercise date is the maturity, and the option cannot be exercised at
    inception. The price tends to the American put as ``exercise_dates`` grows.
    Heston is not supported. Calls are omitted: without dividends and with a
    non-negative rate, exercising them early is never optimal.

    Increase ``grid_size`` like the square root of ``exercise_dates``: under
    Black-Scholes, 512 terms are enough for daily exercise over one year.
    """

    def __init__(self, model, spot, strike, exercise_dates, grid_size=512):
        if not (0 < spot < np.inf and 0 < strike < np.inf):
            raise ValueError("spot and strike must be positive and finite")
        self.induction = BackwardInduction(model, exercise_dates, grid_size)
        self.spot = spot
        self.strike = strike
        self.exercise_dates = exercise_dates

    def price(self):
        """Return the option price."""
        induction = self.induction
        boundary = np.clip(np.log(self.strike / self.spot), induction.a, induction.b)
        values = self._exercise_coefficients(boundary)
        for _ in range(self.exercise_dates - 1):
            boundary = self._exercise_boundary(values)
            values = self._exercise_coefficients(boundary) + induction.continuation_coefficients(
                values, boundary, induction.b
            )
        return induction.continuation_value(0.0, values)

    def _exercise_coefficients(self, boundary):
        """Return the coefficients of the payoff received below ``boundary``."""
        asset, cash = self.induction.payoff_coefficients(self.induction.a, boundary)
        return self.strike * cash - self.spot * asset

    def _exercise_boundary(self, values):
        """Return the log return below which exercising beats continuing."""

        def exercise_gain(x):
            payoff = self.strike - self.spot * np.exp(x)
            return payoff - self.induction.continuation_value(x, values)

        lower = self.induction.a
        upper = np.clip(np.log(self.strike / self.spot), lower, self.induction.b)
        if exercise_gain(upper) >= 0:
            return upper
        if exercise_gain(lower) <= 0:
            return lower
        return brentq(exercise_gain, lower, upper, xtol=1e-12)
