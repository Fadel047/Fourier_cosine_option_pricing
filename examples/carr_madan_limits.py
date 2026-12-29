"""Show where the Carr-Madan formula fails while COS and Lewis still agree."""

import numpy as np
from scipy.integrate import quad

from fourier_cosine_option_pricing import FourierCosineMethod, FourierLewisMethod, HestonModel


def carr_madan_price(model, spot, strike, alpha=1.0):
    """Price a call. The result is only valid if E[S_T^(alpha + 1)] is finite."""
    log_moneyness = np.log(spot / strike)

    def integrand(v):
        transform = model.characteristic_function(v - 1j * (alpha + 1))
        denominator = (alpha + 1j * v) * (alpha + 1 + 1j * v)
        return (np.exp(1j * v * log_moneyness) * transform / denominator).real

    integral, _ = quad(integrand, 0, np.inf, limit=500)
    discount = np.exp(-model.rate * model.maturity)
    return discount * spot * np.exp(alpha * log_moneyness) * integral / np.pi


def main():
    print(" rho      COS    Lewis  Carr-Madan")
    for rho in (-0.7, -0.3, 0.0, 0.3, 0.5, 0.7):
        model = HestonModel(
            kappa=1.0, theta=0.04, rho=rho, eta=1.0, v0=0.04, rate=0.02, maturity=5.0
        )
        cos = FourierCosineMethod(model, 100.0, 100.0, grid_size=4096).price()
        lewis = FourierLewisMethod(model, 100.0, 100.0).price()
        carr_madan = carr_madan_price(model, 100.0, 100.0)
        print(f"{rho:>4} {cos:>8.4f} {lewis:>8.4f} {carr_madan:>11.4f}")


if __name__ == "__main__":
    main()
