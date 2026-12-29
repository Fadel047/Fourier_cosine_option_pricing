# COS Method for Option Pricing

[![CI](https://github.com/Fadel047/Fourier_cosine_option_pricing/actions/workflows/ci.yml/badge.svg)](https://github.com/Fadel047/Fourier_cosine_option_pricing/actions/workflows/ci.yml)

Pricing an option means averaging its payoff over every possible future price. In many
models, the distribution of the log-price has no simple formula, but its Fourier transform,
the characteristic function, does. Using this function, the COS method, introduced by Fang
and Oosterlee, computes prices quickly and accurately with a short sum of cosines.

This project implements it in Python for:

- **European calls and puts**, under Black-Scholes, Heston and Variance Gamma
- **Bermudan puts**, which can be exercised at several dates before maturity
- **Discrete barrier options** (up-and-out calls)

## A quick look

Prices for a spot and strike of 100, a one-year maturity and a 5% rate. Heston and Variance
Gamma are set to match the European prices of Black-Scholes with a 20% volatility:

| | Black-Scholes | Heston | Variance Gamma |
|---|---:|---:|---:|
| European call | 10.45 | 10.45 | 10.45 |
| European put | 5.57 | 5.57 | 5.57 |
| Bermudan put, 12 exercise dates | 6.04 | – | 6.06 |
| Up-and-out call, barrier at 120, 12 dates | 1.85 | – | 2.13 |

The barrier price differs because it depends on the chance of reaching 120, which is not the
same in each model.

The [examples](examples) show the error vanish as cosines are added, and how the number of
exercise or barrier dates changes a price.

## Checking the prices

European prices are checked against the Lewis (2001) formula. It is used instead of
Carr-Madan, which needs a damping factor and can fail when prices have heavy tails
([example](examples/carr_madan_limits.py)).

## References

- Fang & Oosterlee (2008), *A novel pricing method for European options based on
  Fourier-cosine series expansions*
- Fang & Oosterlee (2009), *Pricing early-exercise and discrete barrier options by
  Fourier-cosine series expansions*
- Lewis (2001), *A simple option formula for general jump-diffusion and other exponential
  Lévy processes*
- Carr & Madan (1999), *Option valuation using the fast Fourier transform*
