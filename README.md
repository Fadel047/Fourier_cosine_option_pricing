# COS Method for Option Pricing

[![CI](https://github.com/Fadel047/Fourier_cosine_option_pricing/actions/workflows/ci.yml/badge.svg)](https://github.com/Fadel047/Fourier_cosine_option_pricing/actions/workflows/ci.yml)

Python implementation of the Fourier-cosine (COS) method of Fang & Oosterlee for European
and discretely monitored barrier options.

The COS method applies when the characteristic function of the log return is known. It
expands the density in a cosine series on a truncated interval, then integrates the payoff
against each cosine in closed form. For smooth densities the error decays exponentially
with the number of terms.

## Features

| Method | Product | Models |
|---|---|---|
| `FourierCosineMethod` | European calls and puts, one or many strikes | Black-Scholes, Heston |
| `FourierCosineBarrierMethod` | Discrete up-and-out calls, with or without rebate | Black-Scholes |
| `FourierCarrMadanMethod` | European calls, as an independent benchmark | Black-Scholes, Heston |

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/Fadel047/Fourier_cosine_option_pricing.git
cd Fourier_cosine_option_pricing
python -m pip install -e ".[dev]"
```

## Usage

```python
from fourier_cosine_option_pricing import (
    BlackScholesModel,
    FourierCosineBarrierMethod,
    FourierCosineMethod,
    HestonModel,
)

black_scholes = BlackScholesModel(sigma=0.2, rate=0.05, maturity=1.0)
FourierCosineMethod(black_scholes, spot=100, strike=100).price()  # 10.4506
FourierCosineMethod(black_scholes, spot=100, strike=[90, 100, 110], call=False).price()

# theta and v0 are variances, not volatilities.
heston = HestonModel(
    kappa=1.5768, theta=0.0398, rho=-0.5711, eta=0.5751, v0=0.0175, rate=0.0, maturity=1.0
)
FourierCosineMethod(heston, spot=100, strike=100).price()  # 5.7852

FourierCosineBarrierMethod(
    black_scholes, spot=100, strike=100, barrier=120, monitoring_dates=12, rebate=0.0
).price()  # 1.8494
```

More examples are in [`examples/`](examples).

## Results

Convergence for an at-the-money Black-Scholes call (S = K = 100, σ = 20%, r = 5%, T = 1),
from `examples/convergence.py`:

| Terms | Absolute error |
|---:|---:|
| 8 | 8.5e-01 |
| 16 | 1.7e-02 |
| 32 | 1.9e-07 |
| 64 | below 1e-13 |

The tests also compare Heston prices with the values published by Fang & Oosterlee and with
Carr-Madan, and barrier prices with an independent Gauss-Legendre quadrature (agreement
within 1e-8).

## Numerical notes

- Calls are priced from puts by put-call parity, because the call payoff grows
  exponentially at the upper end of the truncated interval.
- Heston tails are heavier than Gaussian, so the interval spans 24 standard deviations on
  each side of the mean, against 10 for Black-Scholes. Long maturities with a large
  volatility of variance need more terms: with κ = 0.5, η = 1, ρ = -0.9 and T = 10, the
  error is about 5e-3 with 512 terms and 5e-5 with 1024.
- Barriers are monitored at equally spaced dates, maturity included, and the rebate is paid
  at the knock-out date. The backward induction needs independent returns, so it does not
  support Heston.

## Development

```bash
pytest
ruff check .
ruff format --check .
```

## References

- Fang, F. & Oosterlee, C. W. (2008). A novel pricing method for European options based on
  Fourier-cosine series expansions. *SIAM Journal on Scientific Computing*, 31(2), 826-848.
- Fang, F. & Oosterlee, C. W. (2009). Pricing early-exercise and discrete barrier options by
  Fourier-cosine series expansions. *Numerische Mathematik*, 114(1), 27-62.
- Carr, P. & Madan, D. (1999). Option valuation using the fast Fourier transform.
  *Journal of Computational Finance*, 2(4), 61-73.
