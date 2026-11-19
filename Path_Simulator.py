from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


CACHE_DIR = Path("market_cache")


def estimate_historical_gbm_params(
    symbol: str = "SPY",
    start_date: str = "2015-01-01",
    trading_days: int = 252,
    timeout: int = 30,
    retries: int = 3,
    use_cache: bool = True,
) -> tuple[float, float, float]:
    """Fetch daily closes from Yahoo Finance and estimate (S0, annualized_mu, annualized_sigma)."""
    CACHE_DIR.mkdir(exist_ok=True)
    clean_symbol = symbol.strip().upper()
    cache_file = CACHE_DIR / f"{clean_symbol.lower()}_daily.json"

    payload: dict | None = None
    if use_cache and cache_file.exists():
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            payload = None

    if payload is None:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{clean_symbol}?range=max&interval=1d"
        last_err: Exception | None = None

        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                        "Accept": "application/json",
                    },
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw_text = resp.read().decode("utf-8")

                parsed = json.loads(raw_text)
                result_list = parsed.get("chart", {}).get("result") or []
                if not result_list:
                    raise ValueError(f"Empty chart result for {clean_symbol}")

                payload = parsed
                if use_cache:
                    cache_file.write_text(raw_text, encoding="utf-8")
                break
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(2 ** attempt)

        if payload is None:
            raise RuntimeError(f"Failed to fetch {clean_symbol} after {retries} attempts.") from last_err

    res = payload["chart"]["result"][0]
    timestamps = res.get("timestamp") or []
    quote = (res.get("indicators", {}).get("quote") or [{}])[0]

    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None).normalize(),
            "Close": quote.get("close"),
        }
    ).dropna()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna().sort_values("Date").drop_duplicates(subset=["Date"], keep="last").set_index("Date")
    closes = df.loc[start_date:, "Close"]

    if len(closes) < 30:
        raise ValueError(f"Insufficient price observations ({len(closes)}) for {clean_symbol}.")

    log_rets = np.log(closes / closes.shift(1)).dropna().to_numpy()
    # Annualized log-return drift and volatility
    mu_ann = float(log_rets.mean() * trading_days)
    sigma_ann = float(log_rets.std(ddof=1) * np.sqrt(trading_days))
    s0 = float(closes.iloc[-1])
    return s0, mu_ann, sigma_ann


def simulate_gbm_paths(
    s0: float,
    mu: float,
    sigma: float,
    horizon_days: int = 252,
    n_paths: int = 10_000,
    trading_days: int = 252,
    antithetic: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """Simulate GBM price paths of shape (horizon_days + 1, n_paths) in pure NumPy."""
    if s0 <= 0.0:
        raise ValueError("s0 must be positive.")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative.")
    if horizon_days <= 0 or n_paths <= 0:
        raise ValueError("horizon_days and n_paths must be positive integers.")

    rng = np.random.default_rng(seed)
    dt = 1.0 / trading_days
    drift_step = (mu - 0.5 * sigma * sigma) * dt
    vol_step = sigma * np.sqrt(dt)

    if antithetic:
        half = (n_paths + 1) // 2
        z_half = rng.standard_normal((horizon_days, half))
        z = np.concatenate([z_half, -z_half], axis=1)[:, :n_paths]
    else:
        z = rng.standard_normal((horizon_days, n_paths))

    log_increments = drift_step + vol_step * z
    cum_log_rets = np.vstack([
        np.zeros((1, n_paths), dtype=np.float64),
        np.cumsum(log_increments, axis=0),
    ])
    return s0 * np.exp(cum_log_rets)


def summarize_paths(paths: np.ndarray, s0: float) -> None:
    """Print terminal price quantiles, expected return, and max-drawdown distribution."""
    terminal = paths[-1]
    quantiles = np.percentile(terminal, [5, 25, 50, 75, 95])

    # Running peak-to-trough drawdown along each path
    running_max = np.maximum.accumulate(paths, axis=0)
    drawdowns = (paths - running_max) / running_max
    max_dd = drawdowns.min(axis=0)  # Negative numbers (e.g., -0.18 = -18%)

    prob_loss = float((terminal < s0).mean())
    print(f"Initial Price (S0) : {s0:.2f}")
    print(f"Paths / Steps      : {paths.shape[1]:,} paths x {paths.shape[0] - 1} steps")
    print(f"Mean Terminal Price: {terminal.mean():.2f} ({(terminal.mean() / s0 - 1.0):+.2%})")
    print(
        "Terminal Quantiles : "
        f"P05={quantiles[0]:.2f}, P25={quantiles[1]:.2f}, "
        f"P50={quantiles[2]:.2f}, P75={quantiles[3]:.2f}, P95={quantiles[4]:.2f}"
    )
    print(f"Prob(S_T < S0)     : {prob_loss:.2%}")
    print(
        f"Max Drawdown       : Median={np.median(max_dd):.2%}, "
        f"P05 (tail loss)={np.percentile(max_dd, 5):.2%}"
    )


if __name__ == "__main__":
    s0, mu_hat, sigma_hat = estimate_historical_gbm_params(symbol="SPY", start_date="2015-01-01")
    print(f"Estimated from history -> S0={s0:.2f}, mu={mu_hat:+.2%}, sigma={sigma_hat:.2%}")

    paths = simulate_gbm_paths(
        s0=s0,
        mu=mu_hat,
        sigma=sigma_hat,
        horizon_days=252,
        n_paths=20_000,
        antithetic=True,
        seed=42,
    )
    summarize_paths(paths, s0=s0)
