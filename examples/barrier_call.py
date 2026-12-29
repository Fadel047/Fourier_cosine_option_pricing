"""Show how the monitoring frequency lowers an up-and-out call price."""

from fourier_cosine_option_pricing import (
    BlackScholesModel,
    FourierCosineBarrierMethod,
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
        for dates in (1, 4, 12):
            price, with_rebate = (
                FourierCosineBarrierMethod(
                    model, 100.0, 100.0, 120.0, dates, grid_size=1024, rebate=rebate
                ).price()
                for rebate in (0.0, 5.0)
            )
            print(
                f"{name:<14} {dates:>2} dates: {price:.4f}, with a rebate of 5: {with_rebate:.4f}"
            )


if __name__ == "__main__":
    main()
