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

## A quick look

Every price below is a sum of cosines computed by this project, for a spot and strike of
100, a one-year maturity and a 5% rate. Heston and Variance Gamma are set to give the same
European prices as Black-Scholes with a 20% volatility:

| | Black-Scholes | Heston | Variance Gamma |
|---|---:|---:|---:|
| European call | 10.45 | 10.45 | 10.45 |
| European put | 5.57 | 5.57 | 5.57 |
| Bermudan put, 12 exercise dates | 6.04 | – | 6.06 |
| Up-and-out call, barrier at 120, 12 dates | 1.85 | – | 2.13 |

The barrier price still differs: models that agree on simple options can disagree on more
complex ones.

The [examples](examples) show the error vanish as cosines are added, and how the number of
exercise or barrier dates changes a price.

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
