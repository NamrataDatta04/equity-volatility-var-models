"""Return construction and distribution diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_close(name: str) -> pd.Series:
    """'nasdaq' (NASDAQ Composite 1999-2018, bundled with the arch package) or a CSV in data/."""
    if name == "nasdaq":
        from arch.data import nasdaq

        return nasdaq.load()["Adj Close"].rename("close")
    df = pd.read_csv(DATA_DIR / f"{name}_daily_close.csv", parse_dates=["date"]).set_index("date")
    return df["close"].astype(float)


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close).diff().dropna()


def realised_vol(returns, periods=252) -> float:
    return float(np.std(returns, ddof=1) * np.sqrt(periods))


def distribution_report(returns: pd.Series, levels=(0.01, 0.05, 0.95, 0.99)) -> dict:
    """Moments, normality tests and empirical vs fitted-normal quantiles."""
    r = returns.to_numpy()
    mu, sd = r.mean(), r.std(ddof=1)
    jb = stats.jarque_bera(r)
    quant = {f"q{int(lv * 100):02d}": {"empirical": float(np.quantile(r, lv)),
                                       "normal": float(stats.norm.ppf(lv, mu, sd))} for lv in levels}
    four_sigma = np.mean(np.abs(r - mu) > 4 * sd)
    return {
        "n": len(r), "mean_daily": mu, "std_daily": sd, "ann_vol": sd * np.sqrt(252),
        "skew": float(stats.skew(r)), "excess_kurtosis": float(stats.kurtosis(r)),
        "jarque_bera": float(jb.statistic), "jb_p": float(jb.pvalue),
        "four_sigma_days_actual": int(four_sigma * len(r)),
        "four_sigma_days_normal": float(2 * stats.norm.sf(4) * len(r)),
        "quantiles": quant,
        "ljung_box_sq_p": float(_ljung_box(r**2, 10)),
    }


def _ljung_box(x, lags):
    x = x - x.mean()
    n = len(x)
    acf = np.array([np.sum(x[k:] * x[:-k]) / np.sum(x * x) for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(acf**2 / (n - np.arange(1, lags + 1)))
    return 1 - stats.chi2.cdf(q, lags)
