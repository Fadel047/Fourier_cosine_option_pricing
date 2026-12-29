import numpy as np
import pytest
from scipy.special import ndtr

from fourier_cosine_option_pricing import (
    BlackScholesModel,
    FourierCosineBarrierMethod,
    HestonModel,
)

SPOT = 100.0
MODEL = BlackScholesModel(sigma=0.2, rate=0.05, maturity=1.0)


def quadrature_price(model, spot, strike, barrier, dates, rebate):
    """Price by backward induction with Gauss-Legendre quadrature of the Gaussian transition."""
    dt = model.maturity / dates
    deviation = model.sigma * np.sqrt(dt)
    drift = (model.rate - 0.5 * model.sigma**2) * dt
    discount = np.exp(-model.rate * dt)
    start, upper = np.log(spot), np.log(barrier)
    lower = start - 10 * model.sigma * np.sqrt(model.maturity)

    # Splitting at the strike keeps the integrand smooth on each panel.
    edges = np.array([lower, np.log(min(strike, barrier)), upper])
    nodes, weights = np.polynomial.legendre.leggauss(500)
    half_widths = 0.5 * np.diff(edges)[:, np.newaxis]
    y = (edges[:-1, np.newaxis] + half_widths * (nodes + 1)).ravel()
    weights = (half_widths * weights).ravel()

    x = np.append(y, start)[:, np.newaxis]
    kernel = np.exp(-0.5 * ((y - x - drift) / deviation) ** 2) * weights
    kernel *= discount / (deviation * np.sqrt(2 * np.pi))
    knock_out = discount * rebate * ndtr((x[:, 0] + drift - upper) / deviation)

    values = np.maximum(np.exp(y) - strike, 0.0)
    for _ in range(dates):
        continuation = kernel @ values + knock_out
        values = continuation[:-1]
    return continuation[-1]


@pytest.mark.parametrize("rebate", [0.0, 5.0])
@pytest.mark.parametrize("dates", [1, 12, 252])
@pytest.mark.parametrize(("strike", "barrier"), [(100.0, 120.0), (80.0, 105.0), (130.0, 120.0)])
def test_barrier_matches_quadrature(strike, barrier, dates, rebate):
    price = FourierCosineBarrierMethod(MODEL, SPOT, strike, barrier, dates, rebate=rebate).price()
    reference = quadrature_price(MODEL, SPOT, strike, barrier, dates, rebate)
    assert price == pytest.approx(reference, abs=1e-8)


@pytest.mark.parametrize(("rate", "barrier"), [(0.3, 2500.0), (-0.3, 105.0)])
def test_barrier_with_strong_drift(rate, barrier):
    model = BlackScholesModel(sigma=0.05, rate=rate, maturity=10.0)
    price = FourierCosineBarrierMethod(model, SPOT, 100.0, barrier, 12, rebate=5.0).price()
    reference = quadrature_price(model, SPOT, 100.0, barrier, 12, rebate=5.0)
    assert price == pytest.approx(reference, abs=1e-8)


def test_unreachable_barrier_gives_european_price():
    price = FourierCosineBarrierMethod(MODEL, SPOT, 100.0, 1e6, 12).price()
    assert price == pytest.approx(MODEL.closed_form_price(SPOT, 100.0), abs=1e-9)


def test_more_monitoring_dates_lower_the_price():
    prices = [
        FourierCosineBarrierMethod(MODEL, SPOT, 100.0, 120.0, dates).price()
        for dates in (1, 4, 12, 52)
    ]
    assert np.all(np.diff(prices) < 0)


def test_invalid_barrier_inputs_are_rejected():
    heston = HestonModel(kappa=1.5, theta=0.04, rho=-0.7, eta=0.3, v0=0.04, rate=0.02, maturity=1.0)
    with pytest.raises(TypeError):
        FourierCosineBarrierMethod(heston, SPOT, 100.0, 120.0, 12)
    with pytest.raises(ValueError):
        FourierCosineBarrierMethod(MODEL, SPOT, 100.0, 90.0, 12)
    with pytest.raises(ValueError):
        FourierCosineBarrierMethod(MODEL, SPOT, 100.0, 120.0, 0)
    with pytest.raises(ValueError):
        FourierCosineBarrierMethod(MODEL, SPOT, -1.0, 120.0, 12)
    for rebate in (-1.0, np.inf):
        with pytest.raises(ValueError):
            FourierCosineBarrierMethod(MODEL, SPOT, 100.0, 120.0, 12, rebate=rebate)
