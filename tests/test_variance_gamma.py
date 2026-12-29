import numpy as np
import pytest

from fourier_cosine_option_pricing import (
    BlackScholesModel,
    FourierCarrMadanMethod,
    FourierCosineBarrierMethod,
    FourierCosineBermudanMethod,
    FourierCosineMethod,
    VarianceGammaModel,
)

SPOT = 100.0


@pytest.mark.parametrize("theta", [-0.2, 0.0, 0.1])
@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_cos_matches_carr_madan(strike, theta):
    model = VarianceGammaModel(sigma=0.15, theta=theta, nu=0.25, rate=0.03, maturity=1.0)
    cos = FourierCosineMethod(model, SPOT, strike).price()
    assert cos == pytest.approx(FourierCarrMadanMethod(model, SPOT, strike).price(), abs=1e-7)


def test_characteristic_function_is_a_martingale():
    model = VarianceGammaModel(sigma=0.15, theta=-0.2, nu=0.25, rate=0.03, maturity=2.0)
    assert model.characteristic_function(-1j) == pytest.approx(np.exp(0.06), abs=1e-14)


def test_small_nu_converges_to_black_scholes():
    gamma = VarianceGammaModel(sigma=0.2, theta=0.0, nu=1e-8, rate=0.05, maturity=1.0)
    gaussian = BlackScholesModel(sigma=0.2, rate=0.05, maturity=1.0)
    for method, arguments in (
        (FourierCosineMethod, (100.0,)),
        (FourierCosineBarrierMethod, (100.0, 120.0, 12)),
        (FourierCosineBermudanMethod, (100.0, 12)),
    ):
        price = method(gamma, SPOT, *arguments).price()
        assert price == pytest.approx(method(gaussian, SPOT, *arguments).price(), abs=1e-6)


@pytest.mark.parametrize("overrides", [{"sigma": 0.0}, {"nu": -0.1}, {"theta": 5.0}])
def test_invalid_parameters_are_rejected(overrides):
    parameters = dict(sigma=0.15, theta=-0.2, nu=0.25, rate=0.03, maturity=1.0)
    with pytest.raises(ValueError):
        VarianceGammaModel(**(parameters | overrides))
