"""Backward induction on cosine coefficients (Fang & Oosterlee, 2009)."""

from dataclasses import replace
from operator import index

import numpy as np
from scipy.linalg import matmul_toeplitz

from ..models import BlackScholesModel, VarianceGammaModel
from ._integrals import cosine_integrals


class BackwardInduction:
    """Cosine expansion of option values between equally spaced dates.

    The state variable is the log return since inception, log(S_t / S_0). Returns
    over successive periods must be independent, which excludes Heston.
    """

    def __init__(self, model, dates, grid_size):
        if not isinstance(model, (BlackScholesModel, VarianceGammaModel)):
            raise TypeError("the model must be a BlackScholesModel or a VarianceGammaModel")
        if dates < 1 or grid_size < 2:
            raise ValueError("there must be at least 1 date and 2 grid points")
        a, b = model.truncation_range()
        # Extend the maturity range so that it also covers every earlier date.
        mean = 0.5 * (a + b)
        self.a, self.b = a - max(mean, 0.0), b - min(mean, 0.0)
        self.width = self.b - self.a
        self.u = np.arange(index(grid_size)) * np.pi / self.width

        period = replace(model, maturity=model.maturity / index(dates))
        self.weights = np.exp(-period.rate * period.maturity) * period.characteristic_function(
            self.u
        )
        self.weights[0] *= 0.5

    def payoff_coefficients(self, lower, upper):
        """Return the coefficients of exp(x) and 1, both restricted to [lower, upper]."""
        asset, cash = cosine_integrals(self.u, self.a, lower, upper)
        return 2 / self.width * asset, 2 / self.width * cash

    def continuation_value(self, x, values):
        """Return the discounted expectation, at log return ``x``, of the next values."""
        return (self.weights * np.exp(1j * self.u * (x - self.a))).real @ values

    def continuation_coefficients(self, values, lower, upper):
        """Return the coefficients of the continuation value restricted to [lower, upper]."""
        n = len(self.u)
        frequency = np.arange(1 - n, 2 * n - 1) * np.pi / self.width

        def primitive(z):
            half_phase = 0.5 * frequency * z
            return z * np.exp(1j * half_phase) * np.sinc(half_phase / np.pi)

        # The matrix of integrals of exp(i u_j z) cos(u_k z) is Toeplitz plus Hankel,
        # so both products cost O(n log n).
        integral = primitive(upper - self.a) - primitive(lower - self.a)
        weighted = self.weights * values
        toeplitz = matmul_toeplitz((integral[n - 1 :: -1], integral[n - 1 : 2 * n - 1]), weighted)
        hankel = matmul_toeplitz(
            (integral[2 * n - 2 :], integral[2 * n - 2 : n - 2 : -1]), weighted[::-1]
        )
        return (toeplitz + hankel).real / self.width
