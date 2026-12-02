"""One-day Value-at-Risk / Expected Shortfall models and regulatory-style backtests.

VaR and ES are reported as positive loss numbers on log returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .garch import fit_garch, garch_filter


def historical(window_returns, level):
    q = np.quantile(window_returns, 1 - level)
    return -q, -window_returns[window_returns <= q].mean()


def normal(mu, sigma, level):
    z = stats.norm.ppf(1 - level)
    return -(mu + sigma * z), -(mu - sigma * stats.norm.pdf(z) / (1 - level))


def student_t(mu, sigma, nu, level):
    """Unit-variance Student-t VaR/ES scaled by sigma."""
    scale = np.sqrt((nu - 2) / nu)
    q = stats.t.ppf(1 - level, nu)
    es_std = -stats.t.pdf(q, nu) * (nu + q**2) / ((nu - 1) * (1 - level))
    return -(mu + sigma * scale * q), -(mu + sigma * scale * es_std)


def rolling_forecasts(returns: pd.Series, level=0.99, window=1000, refit_every=21, ewma_lambda=0.94):
    """Out-of-sample 1-day VaR/ES forecasts for four models.

    Each forecast for day t uses only data up to t-1. GARCH parameters are re-estimated
    every ``refit_every`` days on the trailing ``window`` and filtered daily in between.
    """
    r = returns.to_numpy()
    idx = returns.index
    rows = []
    ewma_var = r[:window].var()
    fit = None
    for t in range(window, len(r)):
        hist = r[t - window:t]
        ewma_var = ewma_lambda * ewma_var + (1 - ewma_lambda) * r[t - 1] ** 2 if t > window else hist.var()
        if fit is None or (t - window) % refit_every == 0:
            fit = fit_garch(hist, dist="t")
            params = (fit.mu, fit.omega, fit.alpha, fit.beta, fit.nu)
        mu, omega, alpha, beta, nu = params
        s2 = garch_filter(hist - mu, omega, alpha, beta)
        g_var = omega + alpha * (hist[-1] - mu) ** 2 + beta * s2[-1]
        row = {"date": idx[t], "ret": r[t]}
        row["hs_var"], row["hs_es"] = historical(hist[-500:], level)
        row["normal_var"], row["normal_es"] = normal(hist[-500:].mean(), hist[-500:].std(ddof=1), level)
        row["ewma_var"], row["ewma_es"] = normal(0.0, np.sqrt(ewma_var), level)
        row["garch_t_var"], row["garch_t_es"] = student_t(mu, np.sqrt(g_var), nu, level)
        row["garch_vol"] = np.sqrt(g_var * 252)
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def kupiec_pof(breaches: np.ndarray, level: float):
    """Kupiec (1995) proportion-of-failures likelihood-ratio test."""
    n, x = len(breaches), int(breaches.sum())
    p = 1 - level
    phat = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = ((n - x) * np.log(1 - phat) if x < n else 0.0) + (x * np.log(phat) if x > 0 else 0.0)
    lr = -2 * (ll0 - ll1)
    return lr, 1 - stats.chi2.cdf(lr, 1)


def christoffersen_independence(breaches: np.ndarray):
    """Christoffersen (1998) test that breaches do not cluster."""
    b = breaches.astype(int)
    prev, cur = b[:-1], b[1:]
    n00 = np.sum((prev == 0) & (cur == 0))
    n01 = np.sum((prev == 0) & (cur == 1))
    n10 = np.sum((prev == 1) & (cur == 0))
    n11 = np.sum((prev == 1) & (cur == 1))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def ll(p, a, b_):
        out = 0.0
        if a:
            out += a * np.log(1 - p) if p < 1 else -np.inf
        if b_:
            out += b_ * np.log(p) if p > 0 else -np.inf
        return out

    lr = -2 * (ll(pi, n00 + n10, n01 + n11) - ll(pi0, n00, n01) - ll(pi1, n10, n11))
    return lr, 1 - stats.chi2.cdf(lr, 1)


def basel_zone(breaches_250: int) -> str:
    """Basel traffic light for 99% VaR over 250 days."""
    return "green" if breaches_250 <= 4 else ("yellow" if breaches_250 <= 9 else "red")


def backtest(fc: pd.DataFrame, model: str, level=0.99) -> dict:
    var = fc[f"{model}_var"]
    es = fc[f"{model}_es"]
    loss = -fc["ret"]
    breach = (loss > var).to_numpy()
    lr_uc, p_uc = kupiec_pof(breach, level)
    lr_ind, p_ind = christoffersen_independence(breach)
    rolling = pd.Series(breach, index=fc.index).rolling(250).sum().dropna()
    zones = rolling.map(basel_zone).value_counts(normalize=True)
    # ES backtest (Acerbi-Szekely Z2-style): average loss on breach days / ES; 1.0 = ES is right on average
    es_ratio = float((loss[breach] / es[breach]).mean()) if breach.any() else np.nan
    return {
        "model": model,
        "breaches": int(breach.sum()),
        "expected": round((1 - level) * len(breach), 1),
        "breach_rate_pct": 100 * breach.mean(),
        "kupiec_p": p_uc,
        "christoffersen_p": p_ind,
        "conditional_coverage_p": 1 - stats.chi2.cdf(lr_uc + lr_ind, 2),
        "pct_days_red_zone": 100 * float(zones.get("red", 0.0)),
        "loss_to_es_on_breach": es_ratio,
        "avg_var_pct": 100 * float(var.mean()),
    }
