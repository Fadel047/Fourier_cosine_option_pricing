"""COS pricing of discretely monitored barrier options."""

import numpy as np

from ._induction import BackwardInduction


class FourierCosineBarrierMethod:
    """Price an up-and-out call monitored at equally spaced dates.

    The last monitoring date is the maturity. The option is knocked out, and
    ``rebate`` paid immediately, at the first date where the spot is at or above
    ``barrier``. Heston is not supported.

    Increase ``grid_size`` like the square root of ``monitoring_dates``: under
    Black-Scholes, 512 terms are enough for daily monitoring over one year.
    """

    def __init__(self, model, spot, strike, barrier, monitoring_dates, grid_size=512, rebate=0.0):
        if not (0 < spot < np.inf and 0 < strike < np.inf):
            raise ValueError("spot and strike must be positive and finite")
        if not barrier > spot:
            raise ValueError("barrier must be above spot")
        if not 0 <= rebate < np.inf:
            raise ValueError("rebate must be non-negative and finite")
        self.induction = BackwardInduction(model, monitoring_dates, grid_size)
        self.spot = spot
        self.strike = strike
        self.barrier = barrier
        self.monitoring_dates = monitoring_dates
        self.rebate = rebate

    def price(self):
        """Return the option price."""
        induction = self.induction
        a, b = induction.a, induction.b
        knock_out = min(np.log(self.barrier / self.spot), b)
        exercise = np.clip(np.log(self.strike / self.spot), a, knock_out)

        asset, cash = induction.payoff_coefficients(exercise, knock_out)
        _, knocked_out = induction.payoff_coefficients(knock_out, b)
        rebate = self.rebate * knocked_out
        values = self.spot * asset - self.strike * cash + rebate
        for _ in range(self.monitoring_dates - 1):
            values = induction.continuation_coefficients(values, a, knock_out) + rebate
        return induction.continuation_value(0.0, values)
