# Path_Simulator.py

Quick NumPy script for calibrating a Geometric Brownian Motion (GBM) model to historical daily closes and running Monte Carlo path simulations with antithetic variates.

## How it works

The script is split into three main functions:

- `estimate_historical_gbm_params` — Pulls daily close data from Yahoo Finance (with basic retry logic and local JSON caching under `market_cache/` so you don't get rate-limited on repeat runs) and computes the latest spot (`S0`), annualized log-return drift (`mu`), and annualized volatility (`sigma`).
- `simulate_gbm_paths` — Simulates `(horizon_days + 1, n_paths)` price paths in vectorized NumPy using the exact log-normal step (`(mu - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z`) and pairs `Z` with `-Z` when antithetic variates are enabled.
- `summarize_paths` — Prints terminal price percentiles (P05 through P95), `P(S_T < S0)`, and peak-to-trough max drawdown stats across all simulated paths.

## Setup & Usage

Requires Python 3.10+, `numpy`, and `pandas`:

```bash
pip install numpy pandas
python Path_Simulator.py
```

By default, `__main__` calibrates on `SPY` from `2015-01-01` onward and simulates 20,000 paths over 252 trading days:

```text
Estimated from history -> S0=592.40, mu=+13.80%, sigma=+18.40%
Initial Price (S0) : 592.40
Paths / Steps      : 20,000 paths x 252 steps
Mean Terminal Price: 680.12 (+14.81%)
Terminal Quantiles : P05=492.30, P25=595.10, P50=668.40, P75=751.80, P95=882.60
Prob(S_T < S0)     : 24.90%
Max Drawdown       : Median=-11.40%, P05 (tail loss)=-23.80%
```
