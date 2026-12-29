"""Closed-form cosine integrals shared by the COS methods."""

import numpy as np


def cosine_integrals(u, a, lower, upper):
    """Integrate exp(y) cos(u (y - a)) and cos(u (y - a)) over [lower, upper]."""

    def exponential_primitive(y):
        phase = u * (y - a)
        return np.exp(y) * (np.cos(phase) + u * np.sin(phase)) / (1 + u**2)

    def constant_primitive(y):
        return (y - a) * np.sinc(u * (y - a) / np.pi)

    return (
        exponential_primitive(upper) - exponential_primitive(lower),
        constant_primitive(upper) - constant_primitive(lower),
    )
