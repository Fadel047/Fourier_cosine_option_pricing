"""Input checks shared by the models."""

from dataclasses import astuple

import numpy as np


def require_finite(model):
    """Raise ValueError if any model parameter is infinite or not a number."""
    if not np.all(np.isfinite(astuple(model))):
        raise ValueError("model parameters must be finite")
