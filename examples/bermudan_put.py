"""Show how extra exercise dates raise the price of a Bermudan put."""

from fourier_cosine_option_pricing import (
    BlackScholesModel,
    FourierCosineBermudanMethod,
    VarianceGammaModel,
)


def main():
    models = {
        "Black-Scholes": BlackScholesModel(sigma=0.2, rate=0.05, maturity=1.0),
        "Variance Gamma": VarianceGammaModel(
            sigma=0.2001, theta=-0.1, nu=0.1, rate=0.05, maturity=1.0
        ),
    }
    for name, model in models.items():
        for dates in (1, 2, 4, 12):
            price = FourierCosineBermudanMethod(model, 100.0, 100.0, dates, grid_size=1024).price()
            print(f"{name:<14} {dates:>2} dates: {price:.4f}")


if __name__ == "__main__":
    main()
