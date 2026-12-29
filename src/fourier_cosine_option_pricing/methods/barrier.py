"""COS pricing of discretely monitored barrier options (Fang & Oosterlee, 2009)."""

from dataclasses import replace

import numpy as np

from ..models import BlackScholesModel
from ._integrals import cosine_integrals


class FourierCosineBarrierMethod:
    """Price an up-and-out call monitored at equally spaced dates.

    The last monitoring date is the maturity. The option is knocked out, and
    ``rebate`` paid immediately, at the first date where the spot is at or above
    ``barrier``. The recursion needs independent log returns, which excludes Heston.

    Increase ``grid_size`` like the square root of ``monitoring_dates``: 512 terms
    are enough for daily monitoring over one year.
    """

    def __init__(self, model, spot, strike, barrier, monitoring_dates, grid_size=512, rebate=0.0):
        if not isinstance(model, BlackScholesModel):
            raise TypeError("barrier pricing requires a BlackScholesModel")
        if not (spot > 0 and strike > 0):
            raise ValueError("spot and strike must be positive")
        if not barrier > spot:
            raise ValueError("barrier must be above spot")
        if monitoring_dates < 1 or grid_size < 2:
            raise ValueError("monitoring_dates must be at least 1 and grid_size at least 2")
        if not rebate >= 0:
            raise ValueError("rebate must be non-negative")
        self.model = model
        self.spot = spot
        self.strike = strike
        self.barrier = barrier
        self.monitoring_dates = monitoring_dates
        self.grid_size = grid_size
        self.rebate = rebate

    def price(self):
        """Return the option price by backward induction on cosine coefficients."""
        # The state variable is the log return since inception, log(S_t / S_0).
        a, b = self.model.truncation_range()
        # Extend the maturity range so that it also covers every earlier date.
        mean = 0.5 * (a + b)
        a, b = a - max(mean, 0.0), b - min(mean, 0.0)
        knock_out = min(np.log(self.barrier / self.spot), b)
        exercise = np.clip(np.log(self.strike / self.spot), a, knock_out)
        u = np.arange(self.grid_size) * np.pi / (b - a)

        step = replace(self.model, maturity=self.model.maturity / self.monitoring_dates)
        weights = np.exp(-step.rate * step.maturity) * step.characteristic_function(u)
        weights[0] *= 0.5

        asset, cash = cosine_integrals(u, a, exercise, knock_out)
        _, knocked_out = cosine_integrals(u, a, knock_out, b)
        rebate = 2 / (b - a) * self.rebate * knocked_out
        values = 2 / (b - a) * (self.spot * asset - self.strike * cash) + rebate

        transition = (self._survival_matrix(knock_out - a, b - a) * weights).real
        for _ in range(self.monitoring_dates - 1):
            values = transition @ values + rebate
        return (weights * np.exp(-1j * u * a)).real @ values

    def _survival_matrix(self, survival_width, width):
        """Project exp(i u_j z) onto cos(u_k z) over the surviving range [0, survival_width]."""
        n = self.grid_size
        frequency = np.arange(1 - n, 2 * n - 1) * np.pi / width
        half_phase = 0.5 * frequency * survival_width
        integral = survival_width * np.exp(1j * half_phase) * np.sinc(half_phase / np.pi)
        j = np.arange(n)
        k = j[:, np.newaxis]
        return (integral[n - 1 + j + k] + integral[n - 1 + j - k]) / width
