"""GARCH(1,1) by maximum likelihood, with volatility forecasts and variance-swap pricing.

    r_t = mu + e_t,   e_t = sigma_t z_t,   sigma_t^2 = omega + alpha e_{t-1}^2 + beta sigma_{t-1}^2

Innovations z_t are standard normal or standardised Student-t. Returns are in
decimal units (0.01 = 1%).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, signal, special


@dataclass
class GarchFit:
    mu: float
    omega: float
    alpha: float
    beta: float
    nu: float | None  # Student-t degrees of freedom (None = normal)
    loglik: float
    sigma2: np.ndarray  # in-sample conditional variances
    last_resid: float

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def long_run_var(self) -> float:
        return self.omega / (1 - self.persistence)

    @property
    def half_life_days(self) -> float:
        return np.log(0.5) / np.log(self.persistence)

    def next_var(self) -> float:
        """One-step-ahead conditional variance."""
        return self.omega + self.alpha * self.last_resid**2 + self.beta * self.sigma2[-1]

    def forecast_var(self, horizon: int) -> np.ndarray:
        """E[sigma^2_{n+h}] for h = 1..horizon: V_L + (a+b)^(h-1) (sigma^2_{n+1} - V_L)."""
        h = np.arange(horizon)
        return self.long_run_var + self.persistence**h * (self.next_var() - self.long_run_var)

    def vol_term_structure(self, horizons, periods=252) -> np.ndarray:
        """Annualised vol for average variance over each horizon (days)."""
        return np.array([np.sqrt(self.forecast_var(h).mean() * periods) for h in horizons])


def garch_filter(resid, omega, alpha, beta, init_var=None):
    """Conditional variances; the recursion is linear in sigma^2, so it runs as an IIR filter."""
    resid = np.asarray(resid, float)
    s0 = resid.var() if init_var is None else init_var
    drive = omega + alpha * np.concatenate([[0.0], resid[:-1] ** 2])
    drive[0] = s0
    return signal.lfilter([1.0], [1.0, -beta], drive)


def _student_t_logpdf(z, nu):
    """Log density of a unit-variance Student-t."""
    return (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
            - (nu + 1) / 2 * np.log1p(z**2 / (nu - 2)))


def fit_garch(returns, dist="normal") -> GarchFit:
    r = np.asarray(returns, float)
    scale = r.std()
    x = r / scale  # optimise on unit-scale data for numerical stability

    def unpack(p):
        mu, lw, la, lb = p[:4]
        alpha, beta = np.exp(la), np.exp(lb)
        nu = 2.05 + np.exp(p[4]) if dist == "t" else None
        return mu, np.exp(lw), alpha, beta, nu

    def nll(p):
        mu, omega, alpha, beta, nu = unpack(p)
        if alpha + beta >= 0.9999:
            return 1e10
        e = x - mu
        s2 = garch_filter(e, omega, alpha, beta)
        z = e / np.sqrt(s2)
        if dist == "t":
            ll = _student_t_logpdf(z, nu) - 0.5 * np.log(s2)
        else:
            ll = -0.5 * (np.log(2 * np.pi) + np.log(s2) + z**2)
        val = -ll.sum()
        return val if np.isfinite(val) else 1e10

    p0 = [x.mean(), np.log(0.05), np.log(0.08), np.log(0.90)] + ([np.log(6.0)] if dist == "t" else [])
    res = optimize.minimize(nll, p0, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-9})
    res = optimize.minimize(nll, res.x, method="L-BFGS-B")
    mu, omega, alpha, beta, nu = unpack(res.x)
    e = (x - mu) * scale
    sigma2 = garch_filter(x - mu, omega, alpha, beta) * scale**2
    loglik = -res.fun - len(r) * np.log(scale)  # change of variables back to original units
    return GarchFit(mu * scale, omega * scale**2, alpha, beta, nu, float(loglik), sigma2, float(e[-1]))


def variance_swap_fair_strike(fit: GarchFit, days: int, periods=252) -> float:
    """Fair annualised variance strike = expected average variance over the swap's life."""
    return float(fit.forecast_var(days).mean() * periods)


def variance_swap_payoff(notional_var: float, realised_var: float, strike_var: float) -> float:
    """Long variance swap payoff: N_var x (realised variance - strike), both annualised."""
    return notional_var * (realised_var - strike_var)
