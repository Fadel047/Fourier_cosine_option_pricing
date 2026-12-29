import numpy as np
import pytest

from fourier_cosine_option_pricing import (
    BlackScholesModel,
    FourierCosineMethod,
    FourierLewisMethod,
    HestonModel,
)

SPOT = 100.0
STRIKES = np.array([1.0, 50.0, 80.0, 100.0, 120.0, 200.0, 1000.0])


def fang_oosterlee_heston(maturity):
    return HestonModel(
        kappa=1.5768, theta=0.0398, rho=-0.5711, eta=0.5751, v0=0.0175, rate=0.0, maturity=maturity
    )


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize(
    ("sigma", "maturity"), [(0.2, 0.05), (0.2, 1.0), (0.2, 5.0), (0.5, 10.0), (0.6, 30.0)]
)
def test_cos_matches_black_scholes(sigma, maturity, call):
    model = BlackScholesModel(sigma=sigma, rate=0.05, maturity=maturity)
    prices = FourierCosineMethod(model, SPOT, STRIKES, call=call).price()
    np.testing.assert_allclose(
        prices, model.closed_form_price(SPOT, STRIKES, call), rtol=0, atol=1e-10
    )


# Reference prices from Fang & Oosterlee (2008), whose T=1 value is accurate to 2e-8.
@pytest.mark.parametrize(("maturity", "reference"), [(1.0, 5.785155450), (10.0, 22.318945791)])
def test_heston_matches_published_prices(maturity, reference):
    model = fang_oosterlee_heston(maturity)
    assert FourierCosineMethod(model, SPOT, 100.0).price() == pytest.approx(reference, abs=3e-8)
    assert FourierLewisMethod(model, SPOT, 100.0).price() == pytest.approx(reference, abs=3e-8)


@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_cos_matches_lewis(strike):
    model = HestonModel(kappa=1.5, theta=0.04, rho=-0.7, eta=0.3, v0=0.06, rate=0.02, maturity=0.5)
    cos = FourierCosineMethod(model, SPOT, strike).price()
    assert cos == pytest.approx(FourierLewisMethod(model, SPOT, strike).price(), abs=1e-7)


def test_heston_with_an_infinite_second_moment():
    model = HestonModel(kappa=1.0, theta=0.04, rho=0.7, eta=1.0, v0=0.04, rate=0.02, maturity=5.0)
    cos = FourierCosineMethod(model, SPOT, 100.0, grid_size=4096).price()
    assert cos == pytest.approx(FourierLewisMethod(model, SPOT, 100.0).price(), abs=1e-6)


def test_heston_with_heavy_tails():
    model = HestonModel(kappa=0.5, theta=0.04, rho=-0.9, eta=1.0, v0=0.04, rate=0.0, maturity=10.0)
    price = FourierCosineMethod(model, SPOT, 100.0, grid_size=4096).price()
    assert price == pytest.approx(13.0846701, abs=1e-4)


def test_heston_converges_to_black_scholes():
    heston = HestonModel(
        kappa=1.0, theta=0.04, rho=-0.5, eta=1e-6, v0=0.04, rate=0.05, maturity=1.0
    )
    reference = BlackScholesModel(sigma=0.2, rate=0.05, maturity=1.0).closed_form_price(
        SPOT, STRIKES
    )
    np.testing.assert_allclose(
        FourierCosineMethod(heston, SPOT, STRIKES).price(), reference, rtol=0, atol=1e-5
    )


@pytest.mark.parametrize("maturity", [0.1, 1.0, 10.0])
def test_heston_cumulants_match_characteristic_function(maturity):
    model = fang_oosterlee_heston(maturity)
    h = 1e-3
    log_cf = np.log(model.characteristic_function(np.array([h, -h])))
    numerical = (log_cf[0] - log_cf[1]).imag / (2 * h), -log_cf.sum().real / h**2
    assert model.cumulants() == pytest.approx(numerical, rel=1e-4)


def test_vector_strikes_match_scalar_strikes():
    model = fang_oosterlee_heston(1.0)
    scalar = [FourierCosineMethod(model, SPOT, strike).price() for strike in STRIKES]
    np.testing.assert_allclose(
        FourierCosineMethod(model, SPOT, STRIKES).price(), scalar, rtol=0, atol=1e-10
    )


@pytest.mark.parametrize(
    "overrides", [{"rho": 2.0}, {"v0": -0.04}, {"theta": -0.04}, {"kappa": float("nan")}]
)
def test_heston_rejects_invalid_parameters(overrides):
    parameters = dict(kappa=1.5, theta=0.04, rho=-0.7, eta=0.3, v0=0.04, rate=0.02, maturity=1.0)
    with pytest.raises(ValueError):
        HestonModel(**(parameters | overrides))


def test_invalid_european_inputs_are_rejected():
    with pytest.raises(ValueError):
        BlackScholesModel(sigma=0.0, rate=0.05, maturity=1.0)
    with pytest.raises(ValueError):
        BlackScholesModel(sigma=0.2, rate=float("nan"), maturity=1.0)
    model = BlackScholesModel(sigma=0.2, rate=0.05, maturity=1.0)
    for strike in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            FourierCosineMethod(model, SPOT, [100.0, strike])
        with pytest.raises(ValueError):
            FourierLewisMethod(model, SPOT, strike)
    with pytest.raises(ValueError):
        FourierCosineMethod(model, SPOT, 100.0, grid_size=1)
    with pytest.raises(TypeError):
        FourierCosineMethod(model, SPOT, 100.0, grid_size=100.5)
