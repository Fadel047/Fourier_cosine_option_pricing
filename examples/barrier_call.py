"""Show how the monitoring frequency lowers an up-and-out call price."""

from fourier_cosine_option_pricing import BlackScholesModel, FourierCosineBarrierMethod


def main():
    model = BlackScholesModel(sigma=0.2, rate=0.05, maturity=1.0)
    for dates in (1, 4, 12, 52, 252):
        price, with_rebate = (
            FourierCosineBarrierMethod(model, 100.0, 100.0, 120.0, dates, rebate=rebate).price()
            for rebate in (0.0, 5.0)
        )
        print(f"{dates:>3} dates: {price:.6f}, with a rebate of 5: {with_rebate:.6f}")


if __name__ == "__main__":
    main()
