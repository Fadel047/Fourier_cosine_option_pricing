"""Price European options for several models and strikes."""

import numpy as np

from fourier_cosine_option_pricing import (
    BlackScholesModel,
    FourierCosineMethod,
    HestonModel,
    VarianceGammaModel,
)


def main():
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    models = {
        "Black-Scholes": BlackScholesModel(sigma=0.2, rate=0.05, maturity=1.0),
        "Heston": HestonModel(
            kappa=1.5, theta=0.04097, rho=-0.7, eta=0.3, v0=0.04097, rate=0.05, maturity=1.0
        ),
        "Variance Gamma": VarianceGammaModel(
            sigma=0.2001, theta=-0.1, nu=0.1, rate=0.05, maturity=1.0
        ),
    }
    print(f"{'Strike':<20}", strikes)
    for name, model in models.items():
        for call in (True, False):
            prices = FourierCosineMethod(model, 100.0, strikes, call=call).price()
            print(f"{name + (' call' if call else ' put'):<20}", prices.round(4))


if __name__ == "__main__":
    main()
