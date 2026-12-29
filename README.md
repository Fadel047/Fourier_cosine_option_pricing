# COS Method for Option Pricing

[![CI](https://github.com/Fadel047/Fourier_cosine_option_pricing/actions/workflows/ci.yml/badge.svg)](https://github.com/Fadel047/Fourier_cosine_option_pricing/actions/workflows/ci.yml)

Pricing an option means averaging its payoff over every possible future price. In many
models, the distribution of those prices has no simple formula, but its Fourier transform
does. The COS method, introduced by Fang and Oosterlee, uses it to compute the price as a
short sum of cosines, with remarkable speed and accuracy.

This project implements it in Python for:

- **European calls and puts**, under Black-Scholes, Heston and Variance Gamma
- **Bermudan puts**, which can be exercised at several dates before maturity
- **Discrete barrier options** (up-and-out calls)

Bermudan and barrier options are priced under Black-Scholes and Variance Gamma.

## Try it

Install the package from the project folder with `python -m pip install .`, then:

```python
from fourier_cosine_option_pricing import BlackScholesModel, FourierCosineMethod

model = BlackScholesModel(sigma=0.2, rate=0.05, maturity=1.0)
price = FourierCosineMethod(model, spot=100, strike=100).price()
print(f"{price:.4f}")  # 10.4506
```

To see the error vanish as cosines are added, run `python examples/convergence.py`. The
other [examples](examples) cover the other models, Bermudan puts and barrier options.

## Checking the prices

European prices are checked against the Lewis (2001) formula, a different Fourier integral.

The better-known Carr-Madan formula needs a damping factor α and a finite moment
E[S^(α+1)]. When that moment is infinite, it returns a wrong price without any warning:
10.58 instead of 17.90 for a five-year Heston call with a correlation of 0.7. Lewis does
not have this limit. Run `python examples/carr_madan_limits.py` to compare the three.

## References

- Fang & Oosterlee (2008), *A novel pricing method for European options based on
  Fourier-cosine series expansions*
- Fang & Oosterlee (2009), *Pricing early-exercise and discrete barrier options by
  Fourier-cosine series expansions*
- Lewis (2001), *A simple option formula for general jump-diffusion and other exponential
  Lévy processes*
- Carr & Madan (1999), *Option valuation using the fast Fourier transform*
