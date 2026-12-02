"""Reproduce every number and chart in the README.

    python scripts/run_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volrisk import garch, var  # noqa: E402
from volrisk.returns import distribution_report, load_close, log_returns  # noqa: E402

IMG = ROOT / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREEN, ORANGE, RED, GREY, PURPLE = "#2b6cb0", "#2f855a", "#dd6b20", "#c53030", "#8a8a8a", "#805ad5"
MODELS = {"hs": "Historical sim (500d)", "normal": "Normal (500d)", "ewma": "EWMA λ=0.94", "garch_t": "GARCH(1,1)-t"}
out: dict = {}

series = {"NASDAQ Composite": log_returns(load_close("nasdaq")), "TSLA": log_returns(load_close("tsla"))}

# ------------------------------------------------------------ 1. distribution diagnostics
out["distribution"] = {k: distribution_report(v) for k, v in series.items()}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
r = series["NASDAQ Composite"]
axes[0].plot(load_close("nasdaq"), color=BLUE)
axes[0].set_yscale("log")
axes[0].set_title("NASDAQ Composite (log scale)")
axes[1].hist(r, bins=200, density=True, color=BLUE, alpha=0.6, label="daily log returns")
xs = np.linspace(-0.1, 0.1, 400)
axes[1].plot(xs, stats.norm.pdf(xs, r.mean(), r.std()), color=RED, label="normal, same mean/sd")
axes[1].set_xlim(-0.08, 0.08)
axes[1].set_yscale("log")
axes[1].set_ylim(1e-2, 80)
axes[1].set_title("Fat tails: far more extreme days than normal")
axes[1].legend(frameon=False, fontsize=8)
(osm, osr), _ = stats.probplot((r - r.mean()) / r.std(), dist="norm")
axes[2].scatter(osm, osr, s=4, color=BLUE)
axes[2].plot([-4, 4], [-4, 4], color=RED)
axes[2].set_title("Q-Q plot vs normal")
axes[2].set_xlabel("normal quantile")
axes[2].set_ylabel("standardised return")
fig.tight_layout()
fig.savefig(IMG / "fat_tails.png")
plt.close(fig)

# ------------------------------------------------------------ 2. GARCH fits (cross-checked with `arch`)
from arch import arch_model  # noqa: E402

fits = {}
check = []
for name, s in series.items():
    for dist in ("normal", "t"):
        f = garch.fit_garch(s.to_numpy(), dist)
        fits[(name, dist)] = f
        ref = arch_model(s.to_numpy() * 100, dist="t" if dist == "t" else "normal").fit(disp="off")
        check.append({"series": name, "dist": dist, "alpha": f.alpha, "beta": f.beta,
                      "alpha_arch": ref.params["alpha[1]"], "beta_arch": ref.params["beta[1]"],
                      "nu": f.nu, "loglik": f.loglik,
                      "loglik_arch": ref.loglikelihood + len(s) * np.log(100),
                      "persistence": f.persistence, "half_life_days": f.half_life_days,
                      "long_run_vol": np.sqrt(f.long_run_var * 252)})
check = pd.DataFrame(check)
out["garch_fits"] = check.to_dict("records")

fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=False)
for ax, name, c in zip(axes, series, (BLUE, ORANGE), strict=True):
    s = series[name]
    f = fits[(name, "t")]
    ax.plot(s.index, np.abs(s) * np.sqrt(252) * 100, color=GREY, lw=0.5, label="|daily return|, annualised")
    ax.plot(s.index, np.sqrt(f.sigma2 * 252) * 100, color=c, lw=1.2, label="GARCH-t conditional vol")
    ax.axhline(np.sqrt(f.long_run_var * 252) * 100, color="black", ls="--", lw=0.8,
               label=f"long-run vol {np.sqrt(f.long_run_var * 252):.0%}")
    ax.set_ylabel("vol (%)")
    ax.set_title(f"{name}: volatility clusters (half-life {f.half_life_days:.0f} trading days)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_ylim(0, np.percentile(np.abs(s) * np.sqrt(252) * 100, 99.8))
fig.tight_layout()
fig.savefig(IMG / "garch_vol.png")
plt.close(fig)

# ------------------------------------------------------------ 3. vol term structure and variance swaps
f = fits[("NASDAQ Composite", "t")]
s = series["NASDAQ Composite"]
horizons = [1, 5, 10, 21, 42, 63, 126, 252]
ts = {}
for label, date in (("calm: 2017-11-30", "2017-11-30"), ("stress: 2008-10-10", "2008-10-10"),
                    ("end of sample: 2018-12-31", "2018-12-31")):
    i = s.index.get_indexer([pd.Timestamp(date)], method="pad")[0]
    sub = garch.GarchFit(f.mu, f.omega, f.alpha, f.beta, f.nu, f.loglik, f.sigma2[: i + 1], float(s.iloc[i] - f.mu))
    ts[label] = sub.vol_term_structure(horizons)
    realised = s.iloc[i + 1: i + 22]
    out.setdefault("variance_swap_1m", {})[label] = {
        "fair_strike_vol": float(np.sqrt(garch.variance_swap_fair_strike(sub, 21))),
        "realised_vol_next_21d": float(np.sqrt((realised**2).mean() * 252)) if len(realised) == 21 else None,
    }
fig, ax = plt.subplots(figsize=(7, 4))
for (label, v), c in zip(ts.items(), (GREEN, RED, BLUE), strict=True):
    ax.plot(horizons, v * 100, "o-", color=c, label=label)
ax.axhline(np.sqrt(f.long_run_var * 252) * 100, color="black", ls="--", lw=0.8, label="long-run vol")
ax.set_xscale("log")
ax.set_xlabel("horizon (trading days)")
ax.set_ylabel("forecast vol, annualised (%)")
ax.set_title("GARCH volatility term structure: forecasts revert to the long-run level")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "vol_term_structure.png")
plt.close(fig)

# Desk example: given GARCH parameters, price a 20-day variance swap
desk = garch.GarchFit(0.0, 3e-6, 0.10, 0.85, None, 0.0, np.array([0.04 / 252]), 0.0)
desk_var20 = desk.long_run_var + desk.persistence**20 * (0.04 / 252 - desk.long_run_var)
out["desk_example"] = {
    "long_run_vol_annual": float(np.sqrt(desk.long_run_var * 252)),
    "expected_daily_vol_in_20d": float(np.sqrt(desk_var20)),
    "expected_annual_var_in_20d": float(desk_var20 * 252),
    "swap_payoff_vs_strike_0.02_on_1m": garch.variance_swap_payoff(1e6, desk_var20 * 252, 0.02),
}

# ------------------------------------------------------------ 4. VaR / ES backtests
bt_rows = []
forecasts = {}
for name, s in series.items():
    fc = var.rolling_forecasts(s, level=0.99)
    forecasts[name] = fc
    for m in MODELS:
        row = var.backtest(fc, m)
        row.update({"series": name, "model": MODELS[m], "period": f"{fc.index[0]:%Y-%m}–{fc.index[-1]:%Y-%m}"})
        bt_rows.append(row)
bt = pd.DataFrame(bt_rows)[["series", "period", "model", "breaches", "expected", "breach_rate_pct", "kupiec_p",
                            "christoffersen_p", "conditional_coverage_p", "pct_days_red_zone",
                            "loss_to_es_on_breach", "avg_var_pct"]]
out["var_backtest"] = bt.to_dict("records")

gfc = forecasts["NASDAQ Composite"]["2008-09-01":"2009-03-31"]
out["gfc_breaches_sep08_mar09"] = {MODELS[m]: int((-gfc["ret"] > gfc[f"{m}_var"]).sum()) for m in MODELS}
out["gfc_trading_days"] = len(gfc)
fc = forecasts["NASDAQ Composite"]["2007-06-01":"2009-06-30"]
fig, ax = plt.subplots(figsize=(11, 4.5))
loss = -fc["ret"] * 100
ax.bar(fc.index, loss, color=GREY, width=1.5, label="daily loss (%)")
for m, c in (("hs", ORANGE), ("normal", PURPLE), ("garch_t", GREEN)):
    ax.plot(fc.index, fc[f"{m}_var"] * 100, color=c, lw=1.3, label=f"99% VaR: {MODELS[m]}")
    br = loss > fc[f"{m}_var"] * 100
    ax.scatter(fc.index[br], loss[br], color=c, s=14, zorder=3)
ax.set_title("NASDAQ 2007–2009: GARCH VaR reacts within days; 500-day models lag the crisis by months")
ax.set_ylabel("% of portfolio")
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(IMG / "var_backtest_gfc.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
sub = bt[bt.series == "NASDAQ Composite"]
ax.bar(sub.model, sub.breaches, color=[ORANGE, PURPLE, BLUE, GREEN])
ax.axhline(sub.expected.iloc[0], color="black", ls="--", label=f"expected at 99%: {sub.expected.iloc[0]:.0f}")
for i, (b, p) in enumerate(zip(sub.breaches, sub.kupiec_p, strict=True)):
    ax.text(i, b + 1, f"Kupiec p={p:.2f}", ha="center", fontsize=8)
ax.set_ylabel("VaR breaches")
ax.set_title(f"NASDAQ 99% 1-day VaR, {sub.period.iloc[0]}")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(IMG / "breach_counts.png")
plt.close(fig)

(ROOT / "docs" / "results.json").write_text(json.dumps(out, indent=2, default=float))
md = [
    "# Results (generated by scripts/run_analysis.py)\n",
    "## GARCH(1,1) fits (own MLE vs `arch` package)\n", check.round(4).to_markdown(index=False),
    "\n## 99% 1-day VaR backtests\n", bt.round(3).to_markdown(index=False),
    "\n## Distribution diagnostics\n", "```json", json.dumps(out["distribution"], indent=2, default=float), "```",
]
(ROOT / "docs" / "results.md").write_text("\n".join(md))
pd.set_option("display.width", 250)
print(check.round(4).to_string())
print(bt.round(3).to_string())
keys = ("variance_swap_1m", "desk_example", "gfc_breaches_sep08_mar09")
print(json.dumps({k: out[k] for k in keys}, indent=1, default=float))
for k, v in out["distribution"].items():
    print(k, {x: v[x] for x in ("ann_vol", "skew", "excess_kurtosis", "four_sigma_days_actual",
                                 "four_sigma_days_normal", "ljung_box_sq_p")}, v["quantiles"])
