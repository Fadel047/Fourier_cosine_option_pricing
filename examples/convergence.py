"""Compare COS prices with the Black-Scholes closed form as the grid grows."""

from fourier_cosine_option_pricing import BlackScholesModel, FourierCosineMethod


def main():
    spot = strike = 100.0
    model = BlackScholesModel(sigma=0.2, rate=0.05, maturity=1.0)
    reference = model.closed_form_price(spot, strike)
    for grid_size in (8, 16, 32, 64, 128):
        price = FourierCosineMethod(model, spot, strike, grid_size).price()
        print(f"N={grid_size:>3}: COS={price:.8f}, error={abs(price - reference):.1e}")


if __name__ == "__main__":
    main()
