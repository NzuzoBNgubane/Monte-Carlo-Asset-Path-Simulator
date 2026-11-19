# GBM Monte Carlo Asset Path Simulator

A pure NumPy simulation script (`Path_Simulator.py`) that estimates annualized drift and volatility from historical daily prices, simulates Geometric Brownian Motion (GBM) paths using antithetic variates, and summarizes terminal price quantiles, loss probability, and maximum drawdown.

## What It Does

* **Parameter Estimation & Caching (`estimate_historical_gbm_params`):** Downloads daily close data from Yahoo Finance with retries and local JSON caching in `market_cache/`, then estimates latest spot $S_0$, annualized log-return drift $\mu$, and annualized volatility $\sigma$.

* **Path Simulation (`simulate_gbm_paths`):** Generates price paths of shape `(horizon_days + 1, n_paths)` in NumPy using the exact discrete-time GBM step with the $-\frac{1}{2}\sigma^2$ Itô drift correction and optional antithetic normal draws ($Z$ and $-Z$).

* **Path & Tail Diagnostics (`summarize_paths`):** Reports mean terminal price, 5th through 95th terminal price percentiles, probability of finishing below $S_0$, and median plus 5th-percentile maximum peak-to-trough drawdown across simulated paths.

## Requirements

* Python 3.10+

* `numpy`

* `pandas`

Install dependencies via:

```
pip install numpy pandas

```

## Usage

Run the script directly to estimate parameters from `SPY` starting in `2015-01-01` and simulate `20,000` paths over `252` trading days:

```
python Path_Simulator.py

```

### Example Output

```
Estimated from history -> S0=592.40, mu=+13.80%, sigma=+18.40%
Initial Price (S0) : 592.40
Paths / Steps      : 20,000 paths x 252 steps
Mean Terminal Price: 680.12 (+14.81%)
Terminal Quantiles : P05=492.30, P25=595.10, P50=668.40, P75=751.80, P95=882.60
Prob(S_T < S0)     : 24.90%
Max Drawdown       : Median=-11.40%, P05 (tail loss)=-23.80%

```

## Assumptions & Limitations

* **Constant Drift & Volatility:** Assumes stationary log-normal returns with constant $\mu$ and $\sigma$, so it does not capture volatility clustering, fat tails/jumps, or regime shifts.

* **Sample Drift Sensitivity:** Historical mean return estimates are noisy and sensitive to the chosen `start_date`, meaning projected terminal levels reflect historical sample drift rather than a structural forecast.
