import numpy as np
import pytest
from scipy.optimize import brentq

from fourier_cosine_option_pricing import (
    BlackScholesModel,
    FourierCosineBermudanMethod,
    HestonModel,
)

SPOT = 100.0
MODEL = BlackScholesModel(sigma=0.2, rate=0.1, maturity=1.0)


def quadrature_price(model, spot, strike, dates):
    """Price a Bermudan put with Gauss-Legendre panels split at each exercise boundary."""
    dt = model.maturity / dates
    deviation = model.sigma * np.sqrt(dt)
    drift = (model.rate - 0.5 * model.sigma**2) * dt
    scale = np.exp(-model.rate * dt) / (deviation * np.sqrt(2 * np.pi))
    start = np.log(spot)
    reach = 10 * model.sigma * np.sqrt(model.maturity)
    nodes, weights = np.polynomial.legendre.leggauss(300)

    def panels(split):
        edges = np.array([start - reach, split, start + reach])
        half_widths = 0.5 * np.diff(edges)[:, np.newaxis]
        y = edges[:-1, np.newaxis] + half_widths * (nodes + 1)
        return y.ravel(), (half_widths * weights).ravel()

    def continuation(x):
        kernel = np.exp(-0.5 * ((y - np.asarray(x)[..., np.newaxis] - drift) / deviation) ** 2)
        return scale * kernel @ (w * values)

    y, w = panels(np.log(strike))
    values = np.maximum(strike - np.exp(y), 0.0)
    for _ in range(dates - 1):
        boundary = brentq(
            lambda x: strike - np.exp(x) - continuation(x), start - 0.5 * reach, np.log(strike)
        )
        next_y, next_w = panels(boundary)
        next_values = np.where(next_y < boundary, strike - np.exp(next_y), continuation(next_y))
        y, w, values = next_y, next_w, next_values
    return continuation(start)


@pytest.mark.parametrize("dates", [2, 10, 50])
@pytest.mark.parametrize("strike", [90.0, 110.0])
def test_bermudan_matches_quadrature(strike, dates):
    price = FourierCosineBermudanMethod(MODEL, SPOT, strike, dates).price()
    assert price == pytest.approx(quadrature_price(MODEL, SPOT, strike, dates), abs=1e-8)


@pytest.mark.parametrize("strike", [50.0, 100.0, 200.0])
def test_single_exercise_date_gives_european_price(strike):
    price = FourierCosineBermudanMethod(MODEL, SPOT, strike, 1).price()
    assert price == pytest.approx(MODEL.closed_form_price(SPOT, strike, call=False), abs=1e-10)


@pytest.mark.parametrize("rate", [0.0, -0.05])
def test_early_exercise_is_worthless_without_positive_rates(rate):
    model = BlackScholesModel(sigma=0.2, rate=rate, maturity=1.0)
    price = FourierCosineBermudanMethod(model, SPOT, 100.0, 10).price()
    assert price == pytest.approx(model.closed_form_price(SPOT, 100.0, call=False), abs=1e-10)


def test_deep_in_the_money_put_is_exercised_at_the_first_date():
    price = FourierCosineBermudanMethod(MODEL, SPOT, 5000.0, 10).price()
    assert price == pytest.approx(5000.0 * np.exp(-0.01) - SPOT, abs=1e-8)


def test_more_exercise_dates_raise_the_price():
    prices = [
        FourierCosineBermudanMethod(MODEL, SPOT, 110.0, dates).price() for dates in (1, 2, 4, 8, 64)
    ]
    assert np.all(np.diff(prices) > 0)


def test_invalid_bermudan_inputs_are_rejected():
    heston = HestonModel(kappa=1.5, theta=0.04, rho=-0.7, eta=0.3, v0=0.04, rate=0.02, maturity=1.0)
    with pytest.raises(TypeError):
        FourierCosineBermudanMethod(heston, SPOT, 100.0, 10)
    with pytest.raises(TypeError):
        FourierCosineBermudanMethod(MODEL, SPOT, 100.0, 2.5)
    for strike in (0.0, np.inf):
        with pytest.raises(ValueError):
            FourierCosineBermudanMethod(MODEL, SPOT, strike, 10)
    with pytest.raises(ValueError):
        FourierCosineBermudanMethod(MODEL, SPOT, 100.0, 0)
